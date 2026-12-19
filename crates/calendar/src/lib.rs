//! Market-calendar gating and execution timing.
//!
//! The trading clock is always America/New_York. A day's close comes from the
//! broker's calendar as a [`CloseHours`] map: `16:00` on a normal day, `13:00`
//! on an early close, and no entry on a holiday or weekend. Jobs that run at
//! the close are scheduled twice, once for each kind of day, and
//! [`should_execute`] lets exactly one of them through.

use chrono::{DateTime, Duration as ChronoDuration, NaiveDate, NaiveTime, TimeZone, Utc};
use chrono_tz::America::New_York;
use std::collections::BTreeMap;
use std::time::Duration;

/// Marks the trigger scheduled for early-close days.
pub const EARLY: &str = "EARLY";
/// Marks the trigger scheduled for normal days.
pub const NORMAL: &str = "NORMAL";
/// Close time on an early-close day, New York.
pub const EARLY_CLOSE: &str = "13:00";
/// Close time on a normal day, New York.
pub const NORMAL_CLOSE: &str = "16:00";
/// Hour (New York) in which orders go out on an early-close day.
pub const EARLY_EXECUTION_HOUR: u32 = 12;
/// Hour (New York) in which orders go out on a normal day.
pub const NORMAL_EXECUTION_HOUR: u32 = 15;
const MARKET_OPEN: &str = "09:30";

/// Trading calendar slice: date (YYYY-MM-DD) -> close time ("16:00"/"13:00").
/// Dates absent from the map are market holidays.
pub type CloseHours = BTreeMap<String, String>;

/// Why [`should_execute`] held a trigger back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipReason {
    /// The market is closed today.
    Holiday,
    /// The early trigger fired, but today closes at the normal time.
    EarlyTriggerOnNormalDay,
    /// The normal trigger fired, but today closes early.
    NormalTriggerOnEarlyDay,
    /// Today's close is neither [`EARLY_CLOSE`] nor [`NORMAL_CLOSE`], so neither
    /// trigger can be matched to it. Skipping misses a day; letting both
    /// through would trade twice.
    UnknownClose,
    /// The trigger is neither [`EARLY`] nor [`NORMAL`].
    UnknownTrigger,
}

/// At most one of the [`EARLY`] and [`NORMAL`] triggers proceeds on any given
/// trading day: the one matching today's close. Anything unexpected, an
/// unknown trigger or a close that is neither time, proceeds with neither.
pub fn should_execute(calendar: &CloseHours, trigger: &str, today: &str) -> Result<(), SkipReason> {
    let Some(close) = calendar.get(today) else {
        tracing::info!("Today is a holiday, no more processing!");
        return Err(SkipReason::Holiday);
    };
    match (trigger, close.as_str()) {
        (EARLY, EARLY_CLOSE) | (NORMAL, NORMAL_CLOSE) => Ok(()),
        (EARLY, NORMAL_CLOSE) => {
            tracing::info!(
                "This is the early trigger on a normal trading day, no more processing!"
            );
            Err(SkipReason::EarlyTriggerOnNormalDay)
        }
        (NORMAL, EARLY_CLOSE) => {
            tracing::info!(
                "This is the normal trigger on an early trading day, no more processing!"
            );
            Err(SkipReason::NormalTriggerOnEarlyDay)
        }
        (EARLY | NORMAL, _) => {
            tracing::warn!("Unexpected close time {close:?} for {today}, skipping both triggers");
            Err(SkipReason::UnknownClose)
        }
        _ => {
            tracing::warn!("Unknown trigger {trigger:?}, skipping");
            Err(SkipReason::UnknownTrigger)
        }
    }
}

/// Start of the calendar window to fetch close hours for: two weeks back.
pub fn calendar_window_start(today: &str) -> String {
    match NaiveDate::parse_from_str(today, "%Y-%m-%d") {
        Ok(date) => (date - ChronoDuration::weeks(2))
            .format("%Y-%m-%d")
            .to_string(),
        Err(_) => today.to_string(),
    }
}

/// Today's date on the trading clock.
pub fn today_ny(now_utc: DateTime<Utc>) -> String {
    now_utc
        .with_timezone(&New_York)
        .date_naive()
        .format("%Y-%m-%d")
        .to_string()
}

/// Current timestamp on the trading clock, RFC3339 with offset.
pub fn now_ny_rfc3339(now_utc: DateTime<Utc>) -> String {
    now_utc.with_timezone(&New_York).to_rfc3339()
}

/// How long to wait so trades go out at hh:59:48 New York (12 for EARLY, 15 for NORMAL).
/// Returns zero when the target has already passed. Call it only for a trigger
/// [`should_execute`] let through; any trigger but [`NORMAL`] waits for 12.
pub fn sleep_until_execution(now_utc: DateTime<Utc>, trigger: &str) -> Duration {
    let target_hour = if trigger == NORMAL {
        NORMAL_EXECUTION_HOUR
    } else {
        EARLY_EXECUTION_HOUR
    };

    let now_ny = now_utc.with_timezone(&New_York);
    let target_naive = now_ny
        .date_naive()
        .and_time(NaiveTime::from_hms_opt(target_hour, 59, 48).expect("valid time"));
    let target_ny = match New_York.from_local_datetime(&target_naive).earliest() {
        Some(t) => t,
        None => return Duration::ZERO,
    };

    let millis = (target_ny - now_ny).num_milliseconds();
    if millis > 0 {
        Duration::from_millis(millis as u64)
    } else {
        Duration::ZERO
    }
}

/// The regular session on `day` as UTC instants: from 09:30 New York to
/// `close` ("16:00" / "13:00"), daylight saving accounted for. None for a
/// malformed date or time.
pub fn session_utc(day: &str, close: &str) -> Option<(DateTime<Utc>, DateTime<Utc>)> {
    let date = NaiveDate::parse_from_str(day, "%Y-%m-%d").ok()?;
    let at = |hm: &str| {
        let time = NaiveTime::parse_from_str(hm, "%H:%M").ok()?;
        New_York
            .from_local_datetime(&date.and_time(time))
            .single()
            .map(|t| t.with_timezone(&Utc))
    };
    Some((at(MARKET_OPEN)?, at(close)?))
}

/// Gate for the per-minute intraday snapshot job: true when `now` falls within
/// [09:30, today's close] on a trading day.
pub fn within_intraday_window(calendar: &CloseHours, now_utc: DateTime<Utc>) -> bool {
    let now_ny = now_utc.with_timezone(&New_York);
    let today = now_ny.date_naive().format("%Y-%m-%d").to_string();
    let close = match calendar.get(&today) {
        None => return false, // holiday or weekend
        Some(close) => close,
    };
    let hhmm = now_ny.format("%H:%M").to_string();
    hhmm.as_str() >= MARKET_OPEN && hhmm.as_str() <= close.as_str()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utc(s: &str) -> DateTime<Utc> {
        DateTime::parse_from_rfc3339(s).unwrap().with_timezone(&Utc)
    }

    fn cal(entries: &[(&str, &str)]) -> CloseHours {
        entries
            .iter()
            .map(|(d, c)| (d.to_string(), c.to_string()))
            .collect()
    }

    #[test]
    fn session_bounds_follow_daylight_saving() {
        // Standard time (EST, UTC-5), early close.
        assert_eq!(
            session_utc("2026-11-27", EARLY_CLOSE),
            Some((utc("2026-11-27T14:30:00Z"), utc("2026-11-27T18:00:00Z")))
        );
        // Daylight time (EDT, UTC-4), normal close.
        assert_eq!(
            session_utc("2026-06-11", NORMAL_CLOSE),
            Some((utc("2026-06-11T13:30:00Z"), utc("2026-06-11T20:00:00Z")))
        );
        assert_eq!(session_utc("not-a-day", NORMAL_CLOSE), None);
        assert_eq!(session_utc("2026-06-11", "4pm"), None);
    }

    // Ported from ExecutionDeciderTest semantics.

    #[test]
    fn skips_on_holiday() {
        let calendar = cal(&[("2026-06-10", NORMAL_CLOSE)]);
        assert_eq!(
            should_execute(&calendar, NORMAL, "2026-06-11"),
            Err(SkipReason::Holiday)
        );
    }

    #[test]
    fn skips_early_trigger_on_normal_day() {
        let calendar = cal(&[("2026-06-11", NORMAL_CLOSE)]);
        assert_eq!(
            should_execute(&calendar, EARLY, "2026-06-11"),
            Err(SkipReason::EarlyTriggerOnNormalDay)
        );
    }

    #[test]
    fn skips_normal_trigger_on_early_day() {
        let calendar = cal(&[("2026-11-27", EARLY_CLOSE)]);
        assert_eq!(
            should_execute(&calendar, NORMAL, "2026-11-27"),
            Err(SkipReason::NormalTriggerOnEarlyDay)
        );
    }

    #[test]
    fn runs_normal_trigger_on_normal_day() {
        let calendar = cal(&[("2026-06-11", NORMAL_CLOSE)]);
        assert_eq!(should_execute(&calendar, NORMAL, "2026-06-11"), Ok(()));
    }

    #[test]
    fn runs_early_trigger_on_early_day() {
        let calendar = cal(&[("2026-11-27", EARLY_CLOSE)]);
        assert_eq!(should_execute(&calendar, EARLY, "2026-11-27"), Ok(()));
    }

    #[test]
    fn an_unexpected_close_lets_neither_trigger_through() {
        for close in ["14:00", "16:00:00", "4pm"] {
            let calendar = cal(&[("2026-06-11", close)]);
            for trigger in [EARLY, NORMAL] {
                assert_eq!(
                    should_execute(&calendar, trigger, "2026-06-11"),
                    Err(SkipReason::UnknownClose),
                    "{close} {trigger}"
                );
            }
        }
    }

    #[test]
    fn only_the_exact_trigger_names_match() {
        let calendar = cal(&[("2026-06-11", NORMAL_CLOSE)]);
        for trigger in ["normal", "YEARLY", "CLOSE_NORMAL", "EARLY_NORMAL", ""] {
            assert_eq!(
                should_execute(&calendar, trigger, "2026-06-11"),
                Err(SkipReason::UnknownTrigger),
                "{trigger:?}"
            );
        }
    }

    #[test]
    fn calendar_window_starts_two_weeks_back() {
        assert_eq!(calendar_window_start("2026-06-11"), "2026-05-28");
    }

    #[test]
    fn today_ny_handles_utc_evening_rollover() {
        // 01:30 UTC on June 12 is still June 11 in New York.
        assert_eq!(today_ny(utc("2026-06-12T01:30:00Z")), "2026-06-11");
    }

    #[test]
    fn sleeps_until_15_59_48_for_normal_trigger() {
        // 15:58:00 NY in June = 19:58:00 UTC (EDT). Target 15:59:48 -> 108s.
        let d = sleep_until_execution(utc("2026-06-11T19:58:00Z"), NORMAL);
        assert_eq!(d, Duration::from_secs(108));
    }

    #[test]
    fn sleeps_until_12_59_48_for_early_trigger() {
        // 12:58:00 NY on early-close day (EST late Nov = UTC-5) -> 108s.
        let d = sleep_until_execution(utc("2026-11-27T17:58:00Z"), EARLY);
        assert_eq!(d, Duration::from_secs(108));
    }

    #[test]
    fn does_not_sleep_when_target_passed() {
        let d = sleep_until_execution(utc("2026-06-11T20:30:00Z"), NORMAL);
        assert_eq!(d, Duration::ZERO);
    }

    #[test]
    fn intraday_window_open_during_market_hours() {
        let calendar = cal(&[("2026-06-11", NORMAL_CLOSE)]);
        // 10:00 NY (EDT) = 14:00 UTC.
        assert!(within_intraday_window(
            &calendar,
            utc("2026-06-11T14:00:00Z")
        ));
        // 09:30 sharp.
        assert!(within_intraday_window(
            &calendar,
            utc("2026-06-11T13:30:00Z")
        ));
        // 16:00 sharp (inclusive).
        assert!(within_intraday_window(
            &calendar,
            utc("2026-06-11T20:00:00Z")
        ));
    }

    #[test]
    fn intraday_window_closed_outside_market_hours() {
        let calendar = cal(&[("2026-06-11", NORMAL_CLOSE)]);
        // 09:25 NY.
        assert!(!within_intraday_window(
            &calendar,
            utc("2026-06-11T13:25:00Z")
        ));
        // 16:05 NY.
        assert!(!within_intraday_window(
            &calendar,
            utc("2026-06-11T20:05:00Z")
        ));
    }

    #[test]
    fn intraday_window_respects_early_close() {
        let calendar = cal(&[("2026-11-27", EARLY_CLOSE)]);
        // 12:55 NY (EST) = 17:55 UTC -> open.
        assert!(within_intraday_window(
            &calendar,
            utc("2026-11-27T17:55:00Z")
        ));
        // 13:05 NY -> closed.
        assert!(!within_intraday_window(
            &calendar,
            utc("2026-11-27T18:05:00Z")
        ));
    }

    #[test]
    fn intraday_window_closed_on_holiday() {
        let calendar = cal(&[("2026-06-10", NORMAL_CLOSE)]);
        assert!(!within_intraday_window(
            &calendar,
            utc("2026-06-11T14:00:00Z")
        ));
    }
}
