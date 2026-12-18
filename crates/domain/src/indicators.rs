//! Price indicators over one symbol's daily bars.
//!
//! Bars are descending: `bars[0]` is the most recent close. Every function is
//! pure. The ones that index into the bars panic when there aren't enough of
//! them; callers fetch enough history first.
//!
//! `sma` and `roc` are computed by TA-Lib (the `ta-lib` crate).

use crate::model::AggregateBar;
use ta_lib::{Core, OutRange, RetCode};

const DOUBLE_EQUALS_TOLERANCE: f64 = 0.00001;

/// The value TA-Lib computes at the last element of `series`, or `NaN` when it
/// computes none.
fn last_value(
    series: &[f64],
    compute: impl FnOnce(&Core, usize, &mut [f64]) -> Result<OutRange, RetCode>,
) -> f64 {
    let Some(last) = series.len().checked_sub(1) else {
        return f64::NAN;
    };
    let mut out = [0.0];
    match compute(&Core::new(), last, &mut out) {
        Ok(range) if range.count == 1 => out[0],
        _ => f64::NAN,
    }
}

/// `period` as TA-Lib takes it; one too large for `i32` is out of TA-Lib's
/// range anyway, so it maps to a value TA-Lib rejects.
fn ta_period(period: usize) -> i32 {
    i32::try_from(period).unwrap_or(i32::MAX)
}

/// Simple moving average of the `period` most recent closes. A period of 0,
/// or above TA-Lib's maximum of 100000, gives `NaN`.
///
/// # Panics
/// If `bars` holds fewer than `period` bars.
pub fn sma(bars: &[AggregateBar], period: usize) -> f64 {
    // Newest first, so TA-Lib sums in the order recorded results depend on.
    let closes: Vec<f64> = bars[..period].iter().map(|bar| bar.close).collect();
    last_value(&closes, |core, last, out| {
        core.sma(last, last, &closes, ta_period(period), out)
    })
}

/// Rate of change: percent move from `period` bars ago to the latest close.
/// A period of 0, or above TA-Lib's maximum of 100000, gives `NaN`.
///
/// A close of 0 `period` bars ago gives infinity, or `NaN` if the latest
/// close is 0 too.
///
/// # Panics
/// If `bars` holds `period` bars or fewer.
pub fn roc(bars: &[AggregateBar], period: usize) -> f64 {
    let n_periods_ago = bars[period].close;
    if n_periods_ago == 0.0 {
        // TA-Lib reports 0 here; keep the inf or NaN the trace marks degenerate.
        return (bars[0].close - n_periods_ago) / n_periods_ago * 100.0;
    }
    let closes: Vec<f64> = bars[..=period].iter().rev().map(|bar| bar.close).collect();
    // ROCP is (close - old) / old: times 100, the zero-close formula above, to the bit.
    last_value(&closes, |core, last, out| {
        core.rocp(last, last, &closes, ta_period(period), out)
    }) * 100.0
}

/// Close price `offset` bars ago (0 = most recent).
///
/// # Panics
/// If `bars` holds `offset` bars or fewer.
pub fn close(bars: &[AggregateBar], offset: usize) -> f64 {
    bars[offset].close
}

/// Cumulative return over `period` bars, in percent. The same formula as
/// [`roc`], with the same zero-close and panic behavior; strategies name it
/// separately, so it stays a separate function.
pub fn cumulative_return(bars: &[AggregateBar], period: usize) -> f64 {
    roc(bars, period)
}

/// Mean of the `period` most recent daily close-to-close returns, in percent.
/// Needs `period + 1` bars.
pub fn moving_average_return(bars: &[AggregateBar], period: usize) -> f64 {
    let mut sum = 0.0;
    for i in 0..period {
        sum += bars[i].close / bars[i + 1].close - 1.0;
    }
    sum / period as f64 * 100.0
}

/// Wilder-style RSI over the full bar history:
/// gains/losses are computed on chronological bars, smoothed with a modified
/// moving average seeded at the oldest bar, and the last smoothed values form
/// the relative strength.
///
/// Two consequences to keep in mind:
/// - The smoothing starts at the oldest bar given, not from a `period`-bar
///   average, so the result depends on how much history is passed in. The
///   same symbol and period give slightly different values for different
///   history lengths; a backtest matches a live run only with the same depth.
/// - With no gains and no losses (flat prices) the result is 0, not 50. An
///   empty slice or a single bar gives 0 the same way, so callers check the
///   length first (the strategy tree requires at least 2 bars).
/// - "No gains" and "no losses" are tested with a fixed tolerance of 0.00001
///   in price units, not exactly. For sub-cent prices a real but tiny
///   average move counts as none, and the result snaps to 0 or 100.
pub fn rsi(bars: &[AggregateBar], period: usize) -> f64 {
    let chronological: Vec<f64> = bars.iter().rev().map(|b| b.close).collect();

    let gains = step_diffs(&chronological, |today, yesterday| {
        if today > yesterday {
            today - yesterday
        } else {
            0.0
        }
    });
    let losses = step_diffs(&chronological, |today, yesterday| {
        if today < yesterday {
            yesterday - today
        } else {
            0.0
        }
    });

    let average_gain = mma(&gains, period).last().copied().unwrap_or(0.0);
    let average_loss = mma(&losses, period).last().copied().unwrap_or(0.0);

    if double_equals(average_loss, 0.0) {
        if double_equals(average_gain, 0.0) {
            0.0
        } else {
            100.0
        }
    } else {
        let relative_strength = average_gain / average_loss;
        100.0 - (100.0 / (1.0 + relative_strength))
    }
}

fn step_diffs(closes: &[f64], diff: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(closes.len());
    for i in 0..closes.len() {
        if i == 0 {
            out.push(0.0);
        } else {
            out.push(diff(closes[i], closes[i - 1]));
        }
    }
    out
}

/// Modified moving average: seeded with the first value, then
/// `r[i] = (v[i] - r[i-1]) * (1/period) + r[i-1]`.
fn mma(values: &[f64], bar_count: usize) -> Vec<f64> {
    let multiplier = 1.0 / bar_count as f64;
    let mut r: Vec<f64> = Vec::with_capacity(values.len());
    for (i, v) in values.iter().enumerate() {
        if i == 0 {
            r.push(*v);
        } else {
            let prev = r[i - 1];
            r.push((v - prev) * multiplier + prev);
        }
    }
    r
}

fn double_equals(x: f64, y: f64) -> bool {
    (x - y).abs() < DOUBLE_EQUALS_TOLERANCE
}

/// Rounds `original` to `num` decimal places, halves away from zero
/// (1.235 → "1.24", -1.235 → "-1.24"), and formats it with exactly `num`
/// places. It rounds the shortest decimal form of the `f64` (what `{}` prints),
/// not its exact binary value: 1.005 is stored as 1.00499999…, yet gives "1.01".
/// Infinity and `NaN` format as Rust prints them.
///
/// Built on `Decimal`, so it's right only within that type's range: near
/// 1e28 it drops the decimal places, from about 7.9e28 up it returns zero,
/// and it keeps at most 28 places. Dollar amounts are far inside all three.
pub fn trim_decimals(original: f64, num: u32) -> String {
    use rust_decimal::prelude::*;
    use std::str::FromStr;

    if !original.is_finite() {
        return format!("{original:.prec$}", prec = num as usize);
    }
    let shortest = format!("{original}");
    let d = Decimal::from_str(&shortest)
        .or_else(|_| Decimal::from_scientific(&shortest))
        .unwrap_or_default();
    let mut rounded = d.round_dp_with_strategy(num, RoundingStrategy::MidpointAwayFromZero);
    rounded.rescale(num);
    rounded.to_string()
}

/// Population standard deviation of `values`; `NaN` when there are none.
/// `inverse_vol` uses it as a component's volatility, over its daily returns.
pub fn population_sd(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt()
}

/// Mean of a series of daily returns (as fractions: 0.01 is 1%), in percent.
/// [`moving_average_return`] over a return series instead of price bars;
/// `NaN` for an empty series. `filter` ranks sub-strategies with it.
pub fn average_return(returns: &[f64]) -> f64 {
    returns.iter().sum::<f64>() / returns.len() as f64 * 100.0
}

/// Total return from compounding a series of daily returns (as fractions),
/// in percent: [`cumulative_return`] over a return series instead of price
/// bars. 0 for an empty series. `filter` ranks sub-strategies with it.
pub fn compound_return(returns: &[f64]) -> f64 {
    (returns.iter().map(|r| 1.0 + r).product::<f64>() - 1.0) * 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bars(closes: &[f64]) -> Vec<AggregateBar> {
        closes
            .iter()
            .enumerate()
            .map(|(i, c)| AggregateBar {
                timestamp: format!("2026-01-{:02}", 30 - i),
                close: *c,
                high: *c,
                low: *c,
            })
            .collect()
    }

    fn assert_close(expected: f64, actual: f64, tolerance: f64) {
        assert!(
            (expected - actual).abs() < tolerance,
            "expected {expected} but was {actual}"
        );
    }

    #[test]
    fn sma_calculates_simple_moving_average() {
        let b = bars(&[10.0, 20.0, 30.0, 40.0, 50.0]);
        assert_close(20.0, sma(&b, 3), 1e-5);
        assert_close(30.0, sma(&b, 5), 1e-5);
    }

    #[test]
    fn sma_handles_single_period() {
        let b = bars(&[25.0]);
        assert_close(25.0, sma(&b, 1), 1e-5);
    }

    #[test]
    fn roc_calculates_rate_of_change() {
        let b = bars(&[110.0, 105.0, 100.0, 95.0, 90.0]);
        assert_close(4.76190476, roc(&b, 1), 1e-4);
        assert_close(22.22222222, roc(&b, 4), 1e-4);
    }

    #[test]
    fn roc_handles_negative_rate_of_change() {
        let b = bars(&[90.0, 95.0, 100.0, 105.0, 110.0]);
        assert_close(-18.18181818, roc(&b, 4), 1e-4);
    }

    #[test]
    fn roc_zero_previous_close_returns_infinity() {
        let b = bars(&[100.0, 0.0]);
        let r = roc(&b, 1);
        assert!(r.is_infinite() && r > 0.0);
    }

    #[test]
    fn roc_zero_over_zero_is_nan() {
        let b = bars(&[0.0, 0.0]);
        assert!(roc(&b, 1).is_nan());
    }

    #[test]
    fn close_returns_price_at_offset() {
        let b = bars(&[10.0, 20.0, 30.0, 40.0, 50.0]);
        assert_close(10.0, close(&b, 0), 1e-5);
        assert_close(30.0, close(&b, 2), 1e-5);
        assert_close(50.0, close(&b, 4), 1e-5);
    }

    #[test]
    fn rsi_above_50_for_upward_trend() {
        let b = bars(&[
            50.0, 48.0, 46.0, 44.0, 42.0, 40.0, 38.0, 36.0, 34.0, 32.0, 30.0, 28.0, 26.0, 24.0,
            22.0,
        ]);
        assert!(rsi(&b, 14) > 50.0);
    }

    #[test]
    fn rsi_below_50_for_downward_trend() {
        let b = bars(&[
            22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0, 40.0, 42.0, 44.0, 46.0, 48.0,
            50.0,
        ]);
        assert!(rsi(&b, 14) < 50.0);
    }

    #[test]
    fn rsi_is_100_when_all_gains() {
        let b = bars(&[
            20.0, 19.0, 18.0, 17.0, 16.0, 15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0,
        ]);
        assert_close(100.0, rsi(&b, 14), 1e-5);
    }

    #[test]
    fn rsi_is_0_when_all_losses() {
        let b = bars(&[
            6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0,
        ]);
        assert_close(0.0, rsi(&b, 14), 1e-5);
    }

    #[test]
    fn rsi_is_0_for_flat_prices() {
        let b = bars(&[100.0; 15]);
        assert_close(0.0, rsi(&b, 14), 1e-5);
    }

    #[test]
    fn rsi_within_range_for_mixed_data() {
        let b = bars(&[
            45.0, 44.0, 46.0, 43.0, 47.0, 42.0, 48.0, 41.0, 49.0, 40.0, 50.0, 39.0, 51.0, 38.0,
            52.0,
        ]);
        let r = rsi(&b, 14);
        assert!(r > 0.0 && r < 100.0);
    }

    #[test]
    fn rsi_around_50_for_balanced_data() {
        let b = bars(&[
            50.0, 48.0, 52.0, 46.0, 54.0, 44.0, 56.0, 42.0, 58.0, 40.0, 60.0, 38.0, 62.0, 36.0,
            64.0,
        ]);
        let r = rsi(&b, 14);
        assert!((40.0..=60.0).contains(&r), "expected ~50, was {r}");
    }

    #[test]
    fn rsi_handles_small_period() {
        let b = bars(&[103.0, 102.0, 101.0]);
        let r = rsi(&b, 2);
        assert!((0.0..=100.0).contains(&r));
    }

    #[test]
    fn cumulative_return_positive() {
        let b = bars(&[115.0, 110.0, 105.0, 100.0]);
        assert_close(15.0, cumulative_return(&b, 3), 1e-5);
    }

    #[test]
    fn cumulative_return_negative() {
        let b = bars(&[85.0, 90.0, 95.0, 100.0]);
        assert_close(-15.0, cumulative_return(&b, 3), 1e-5);
    }

    #[test]
    fn cumulative_return_zero_when_no_change() {
        let b = bars(&[100.0, 105.0, 95.0, 100.0]);
        assert_close(0.0, cumulative_return(&b, 3), 1e-5);
    }

    #[test]
    fn cumulative_return_period_of_one() {
        let b = bars(&[110.0, 100.0]);
        assert_close(10.0, cumulative_return(&b, 1), 1e-5);
    }

    #[test]
    fn rsi_depends_on_history_length() {
        // The smoothing starts at the oldest bar, so trimming old history
        // changes the value. Pinned exactly: a change here changes strategies.
        let b = bars(&[
            52.0, 50.0, 51.0, 49.0, 48.0, 50.0, 47.0, 46.0, 48.0, 45.0, 44.0, 46.0, 43.0, 42.0,
            44.0, 41.0, 40.0, 42.0, 39.0, 38.0,
        ]);
        assert_close(69.7078066649, rsi(&b, 14), 1e-9);
        assert_close(67.6838150909, rsi(&b[..15], 14), 1e-9);
    }

    #[test]
    #[should_panic]
    fn sma_panics_without_enough_bars() {
        sma(&bars(&[10.0, 20.0]), 3);
    }

    #[test]
    #[should_panic]
    fn roc_panics_without_enough_bars() {
        roc(&bars(&[10.0, 20.0]), 2);
    }

    #[test]
    fn trim_decimals_rounds_the_printed_value() {
        assert_eq!("1.01", trim_decimals(1.005, 2));
        assert_eq!("inf", trim_decimals(f64::INFINITY, 2));
    }

    #[test]
    fn moving_average_return_averages_daily_returns_in_percent() {
        // Newest first: 121 <- 110 <- 100 is +10% then +10%; 100 <- 50 is +100%.
        let b = bars(&[121.0, 110.0, 100.0, 50.0]);
        assert_close(10.0, moving_average_return(&b, 2), 1e-9);
        assert_close(40.0, moving_average_return(&b, 3), 1e-9);
    }

    #[test]
    fn moving_average_return_of_a_falling_series_is_negative() {
        let b = bars(&[90.0, 100.0]);
        assert_close(-10.0, moving_average_return(&b, 1), 1e-9);
    }

    #[test]
    fn population_sd_of_alternating_returns_is_their_size() {
        assert_close(0.02, population_sd(&[0.02, -0.02, 0.02, -0.02]), 1e-12);
        assert_close(0.0, population_sd(&[0.01, 0.01, 0.01]), 1e-12);
        assert!(population_sd(&[]).is_nan());
    }

    #[test]
    fn average_return_is_the_mean_in_percent() {
        assert_close(10.0, average_return(&[0.1, 0.1]), 1e-9);
        assert_close(40.0, average_return(&[0.1, 0.1, 1.0]), 1e-9);
        assert!(average_return(&[]).is_nan());
    }

    #[test]
    fn compound_return_compounds_in_percent() {
        // +10% then +10% is +21%, not +20%.
        assert_close(21.0, compound_return(&[0.1, 0.1]), 1e-9);
        assert_close(-19.0, compound_return(&[-0.1, -0.1]), 1e-9);
        assert_close(0.0, compound_return(&[]), 1e-12);
    }

    #[test]
    fn trim_decimals_half_up() {
        assert_eq!("1.24", trim_decimals(1.235, 2));
        assert_eq!("1.23", trim_decimals(1.234, 2));
        assert_eq!("100.00", trim_decimals(100.0, 2));
        assert_eq!("-1.24", trim_decimals(-1.235, 2));
        assert_eq!("0.123457", trim_decimals(0.1234567, 6));
    }
}
