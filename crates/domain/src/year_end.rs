//! Year-end stop: on a set day each December stop rebalancing, sell the book,
//! and stay out until told to resume.
//!
//! The stop is a pure function of the date and the config, like the drawdown
//! guard: there is no "stopped" flag to persist or drift. From the first close
//! on or after `sell_on` the strategy stops rebalancing, and it stays stopped,
//! into the new year, until `resume_on` names a date after that stop. A resume
//! date only answers the stop before it, so next December stops again without
//! anyone touching the config.
//!
//! Without `park_in` the whole book goes to cash. With it, only a share of the
//! year's gain goes to cash (the money to take out) and the rest is parked in
//! that fund, which keeps earning and is not sold.

use rust_decimal::prelude::ToPrimitive;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct YearEndStop {
    /// Month and day, `MM-DD`. The book is sold at the first close on or after
    /// this date each year (a weekend or holiday rolls to the next session).
    pub sell_on: String,
    /// First year the stop applies. Without it a newly added stop would read
    /// last December's date as already passed and sell on the day it deployed.
    pub first_year: i32,
    /// `YYYY-MM-DD`: trading resumes at the close on this date. Absent, or
    /// dated on or before the latest stop, the strategy stays in cash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_on: Option<String>,
    /// A fund to hold while stopped, such as a T-bill fund. Absent: all cash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub park_in: Option<String>,
    /// With `park_in`: the share of the year's gain kept in cash to take out,
    /// 0 to 1 (`0.5` = half). The rest of the account goes to `park_in`. A year
    /// with no gain keeps no cash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cash_share_of_gain: Option<Decimal>,
}

/// One daily close for [`year_gain`]: the trading day, the account's equity,
/// and the running total of money put in less money taken out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Close<'a> {
    pub day: &'a str,
    pub equity: f64,
    pub invested: f64,
}

/// The account's gain in `year`, in dollars, up to `now`: the change in equity
/// less the money moved in or out, so a deposit is not a gain and a withdrawal
/// is not a loss. Measured from the last close of the prior year, or from the
/// first close on record when the account began during the year. `None` when
/// there is no close to measure from.
///
/// `closes` may come in any order: the base is picked by date.
pub fn year_gain(year: i32, closes: &[Close], now: Close) -> Option<f64> {
    let year_start = format!("{year:04}-01-01");
    let base = closes
        .iter()
        .filter(|c| c.day < year_start.as_str())
        .max_by_key(|c| c.day)
        .or_else(|| closes.iter().min_by_key(|c| c.day))?;
    Some((now.equity - now.invested) - (base.equity - base.invested))
}

/// Where the stop stands on a given day.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StopReading {
    /// True when the close on that day holds cash instead of rebalancing.
    pub active: bool,
    /// While active: the date the current stop began. Otherwise: the next one.
    pub sell_on: String,
    /// The configured resume date, when it answers the current stop and is
    /// still ahead.
    pub resume_on: Option<String>,
}

fn month_day(text: &str) -> Option<(u32, u32)> {
    let (m, d) = text.split_once('-')?;
    if m.len() != 2 || d.len() != 2 {
        return None;
    }
    let (m, d): (u32, u32) = (m.parse().ok()?, d.parse().ok()?);
    let longest = match m {
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => return None,
    };
    (1..=longest).contains(&d).then_some((m, d))
}

fn is_date(text: &str) -> bool {
    let bytes = text.as_bytes();
    text.len() == 10
        && bytes[4] == b'-'
        && text[..4].chars().all(|c| c.is_ascii_digit())
        && month_day(&text[5..]).is_some()
}

impl YearEndStop {
    /// Dollars kept in cash at the stop, out of `equity`, for a year that
    /// gained `gain`. Without `park_in` that is everything.
    pub fn cash_to_keep(&self, gain: f64, equity: f64) -> f64 {
        if self.park_in.is_none() {
            return equity.max(0.0);
        }
        let share = self
            .cash_share_of_gain
            .and_then(|s| s.to_f64())
            .unwrap_or(0.0);
        (share * gain).clamp(0.0, equity.max(0.0))
    }

    pub fn validate(&self) -> Result<(), String> {
        if month_day(&self.sell_on).is_none() {
            return Err(format!(
                "year_end_stop sell_on must be a month and day like \"12-22\" (got {:?})",
                self.sell_on
            ));
        }
        if !(2000..=2200).contains(&self.first_year) {
            return Err(format!(
                "year_end_stop first_year must be a calendar year (got {})",
                self.first_year
            ));
        }
        if let Some(resume) = &self.resume_on {
            if !is_date(resume) {
                return Err(format!(
                    "year_end_stop resume_on must be a date like \"2027-01-04\" (got {resume:?})"
                ));
            }
        }
        if let Some(symbol) = &self.park_in {
            if symbol.is_empty() || !symbol.chars().all(|c| c.is_ascii_uppercase() || c == '.') {
                return Err(format!(
                    "year_end_stop park_in must be a ticker like \"BIL\" (got {symbol:?})"
                ));
            }
        }
        match (self.cash_share_of_gain, &self.park_in) {
            (Some(share), _) if share < Decimal::ZERO || share > Decimal::ONE => {
                return Err(format!(
                    "year_end_stop cash_share_of_gain must be between 0 and 1 (got {share})"
                ))
            }
            (Some(_), None) => {
                return Err(
                    "year_end_stop cash_share_of_gain needs park_in: without it everything goes to cash"
                        .to_string(),
                )
            }
            _ => {}
        }
        Ok(())
    }

    /// The stop's state on `today` (`YYYY-MM-DD`). Dates in that form sort as
    /// text, so the comparisons need no calendar.
    pub fn read(&self, today: &str) -> StopReading {
        let year: i32 = today.get(..4).and_then(|y| y.parse().ok()).unwrap_or(0);
        let stop_in = |y: i32| format!("{y:04}-{}", self.sell_on);
        let this_year = stop_in(year);
        // The latest stop date already reached, if the stop existed that year.
        let latest = if today >= this_year.as_str() {
            (year >= self.first_year).then_some(this_year.clone())
        } else {
            (year > self.first_year).then(|| stop_in(year - 1))
        };
        let upcoming = || {
            let next = if today < this_year.as_str() {
                year
            } else {
                year + 1
            };
            stop_in(next.max(self.first_year))
        };
        let Some(began) = latest else {
            return StopReading {
                active: false,
                sell_on: upcoming(),
                resume_on: None,
            };
        };
        // Only a resume date after this stop answers it.
        let resume = self.resume_on.as_deref().filter(|r| *r > began.as_str());
        match resume {
            Some(r) if r <= today => StopReading {
                active: false,
                sell_on: upcoming(),
                resume_on: None,
            },
            _ => StopReading {
                active: true,
                sell_on: began,
                resume_on: resume.map(str::to_string),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stop(resume_on: Option<&str>) -> YearEndStop {
        YearEndStop {
            sell_on: "12-22".to_string(),
            first_year: 2026,
            resume_on: resume_on.map(str::to_string),
            park_in: None,
            cash_share_of_gain: None,
        }
    }

    fn parked(share: f64) -> YearEndStop {
        let share = Decimal::try_from(share).unwrap();
        YearEndStop {
            park_in: Some("SAFE".to_string()),
            cash_share_of_gain: Some(share),
            ..stop(None)
        }
    }

    #[test]
    fn validate_checks_the_parking_fields() {
        assert!(parked(0.25).validate().is_ok());
        assert!(parked(0.0).validate().is_ok());
        assert!(parked(1.0).validate().is_ok());
        assert!(parked(1.5).validate().is_err());
        assert!(parked(-0.1).validate().is_err());
        let no_fund = YearEndStop {
            park_in: None,
            ..parked(0.25)
        };
        assert!(no_fund.validate().is_err());
        let bad = YearEndStop {
            park_in: Some("safe".to_string()),
            ..parked(0.25)
        };
        assert!(bad.validate().is_err());
        // A fund with no cash share parks everything.
        let all_in = YearEndStop {
            cash_share_of_gain: None,
            ..parked(0.25)
        };
        assert!(all_in.validate().is_ok());
        assert_eq!(all_in.cash_to_keep(40_000.0, 150_000.0), 0.0);
    }

    #[test]
    fn keeps_a_share_of_the_gain_in_cash_and_none_after_a_loss() {
        let s = parked(0.25);
        assert_eq!(s.cash_to_keep(40_000.0, 150_000.0), 10_000.0);
        assert_eq!(s.cash_to_keep(-10_000.0, 95_000.0), 0.0);
        // Never more than the account.
        assert_eq!(parked(1.0).cash_to_keep(180_000.0, 160_000.0), 160_000.0);
        // Without a fund to park in, everything is cash.
        assert_eq!(stop(None).cash_to_keep(40_000.0, 150_000.0), 150_000.0);
    }

    fn close(day: &str, equity: f64, invested: f64) -> Close<'_> {
        Close {
            day,
            equity,
            invested,
        }
    }

    #[test]
    fn year_gain_runs_from_the_last_close_of_the_prior_year_net_of_flows() {
        let closes = [
            close("2025-12-30", 96_000.0, 80_000.0),
            close("2025-12-31", 100_000.0, 80_000.0),
            // A $10k deposit in March, a $4k withdrawal in June.
            close("2026-03-02", 120_000.0, 90_000.0),
            close("2026-06-01", 128_000.0, 86_000.0),
        ];
        let now = close("2026-12-22", 145_000.0, 86_000.0);
        // 145 - 100 = 45 more equity, of which a net 6 was money moved in.
        assert_eq!(year_gain(2026, &closes, now), Some(39_000.0));
        // Newest first, like the daily bars, gives the same answer.
        let mut newest_first = closes;
        newest_first.reverse();
        assert_eq!(year_gain(2026, &newest_first, now), Some(39_000.0));
    }

    #[test]
    fn year_gain_for_an_account_opened_during_the_year_starts_at_its_first_close() {
        let closes = [close("2026-02-02", 100_000.0, 100_000.0)];
        let now = close("2026-12-22", 130_000.0, 100_000.0);
        assert_eq!(year_gain(2026, &closes, now), Some(30_000.0));
        assert_eq!(year_gain(2026, &[], now), None);
        // The earliest close is the base, whatever the order.
        let closes = [
            close("2026-05-01", 115_000.0, 100_000.0),
            close("2026-02-02", 100_000.0, 100_000.0),
        ];
        assert_eq!(year_gain(2026, &closes, now), Some(30_000.0));
    }

    #[test]
    fn trades_normally_before_the_first_stop() {
        let r = stop(None).read("2026-12-21");
        assert!(!r.active);
        assert_eq!(r.sell_on, "2026-12-22");
    }

    #[test]
    fn last_years_date_does_not_stop_a_newly_added_rule() {
        // Dec 22 2025 has passed, but the rule starts in 2026.
        assert!(!stop(None).read("2026-12-02").active);
        assert!(!stop(None).read("2026-01-05").active);
    }

    #[test]
    fn stops_on_the_day_and_stays_stopped_into_the_new_year() {
        for day in [
            "2026-12-22",
            "2026-12-23",
            "2026-12-31",
            "2027-01-04",
            "2027-06-01",
        ] {
            let r = stop(None).read(day);
            assert!(r.active, "{day}");
            assert_eq!(r.sell_on, "2026-12-22");
            assert_eq!(r.resume_on, None);
        }
    }

    #[test]
    fn a_weekend_stop_date_takes_effect_at_the_next_session() {
        // Dec 22 2029 is a Saturday: Friday still trades, Monday is stopped.
        let s = YearEndStop {
            first_year: 2029,
            ..stop(None)
        };
        assert!(!s.read("2029-12-21").active);
        assert!(s.read("2029-12-24").active);
    }

    #[test]
    fn resumes_at_the_close_on_the_resume_date() {
        let s = stop(Some("2027-01-04"));
        let before = s.read("2026-12-31");
        assert!(before.active);
        assert_eq!(before.resume_on.as_deref(), Some("2027-01-04"));
        let on = s.read("2027-01-04");
        assert!(!on.active);
        assert_eq!(on.sell_on, "2027-12-22");
        assert!(!s.read("2027-07-01").active);
    }

    #[test]
    fn an_old_resume_date_does_not_cancel_the_next_stop() {
        let s = stop(Some("2027-01-04"));
        let r = s.read("2027-12-22");
        assert!(r.active);
        assert_eq!(r.sell_on, "2027-12-22");
        assert_eq!(r.resume_on, None);
        assert!(s.read("2028-02-01").active);
    }

    #[test]
    fn a_resume_date_before_the_stop_is_ignored() {
        assert!(stop(Some("2026-12-22")).read("2026-12-23").active);
        assert!(stop(Some("2026-06-01")).read("2026-12-23").active);
    }

    #[test]
    fn validate_rejects_malformed_dates() {
        assert!(stop(None).validate().is_ok());
        assert!(stop(Some("2027-01-04")).validate().is_ok());
        assert!(stop(Some("Jan 4")).validate().is_err());
        assert!(stop(Some("2027-13-01")).validate().is_err());
        for bad in ["1222", "12-32", "13-01", "2-30", "02-30", "Dec 22"] {
            let s = YearEndStop {
                sell_on: bad.to_string(),
                ..stop(None)
            };
            assert!(s.validate().is_err(), "{bad}");
        }
        let s = YearEndStop {
            first_year: 26,
            ..stop(None)
        };
        assert!(s.validate().is_err());
    }
}
