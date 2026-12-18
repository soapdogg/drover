//! Drawdown guard: a circuit breaker on the whole book.
//!
//! When the account closes far enough below its peak, every risk weight is
//! scaled down and the difference parked in a cash-like symbol. Full size
//! resumes once the account has recovered part of the way, so the guard does
//! not flip back and forth around a single line.
//!
//! The guard reads closing values only. The caller passes the daily-snapshot
//! index, which ends at the previous close, so a decision is a pure function of
//! recorded history: the same history always gives the same answer, and there
//! is no extra state to persist or drift. The cost is a one-day lag (a close
//! below the line acts at the next rebalance), which is how the rule was
//! backtested.

use crate::model::{TargetAllocation, CASH};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Slack on the line comparisons, so a close that lands exactly on a line
/// counts as reaching it despite float rounding (0.8 / 1.0 − 1 is a hair
/// above −0.2 in binary).
const LINE_TOLERANCE: f64 = 1e-9;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DrawdownGuard {
    /// Decline from peak, as a positive fraction, at or beyond which exposure
    /// is cut. `0.30` cuts once a close is 30% or more below the peak.
    pub cut_at: f64,
    /// Decline from peak at or inside which full exposure resumes. Must be
    /// smaller than `cut_at`; the gap between the two is the hysteresis band.
    pub restore_at: f64,
    /// Multiplier on every risk weight while the guard is engaged (`0.5` =
    /// half size). The safe symbol and cash are never scaled.
    pub scale: Decimal,
    /// Symbol that receives the weight freed by scaling.
    pub safe_symbol: String,
}

/// The guard's verdict at the latest close.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuardReading {
    /// Latest close's decline from the running peak, as a non-positive
    /// fraction (`-0.21` = 21% below the peak).
    pub drawdown: f64,
    pub engaged: bool,
}

impl DrawdownGuard {
    pub fn validate(&self) -> Result<(), String> {
        if !(self.restore_at > 0.0 && self.restore_at < self.cut_at && self.cut_at < 1.0) {
            return Err(format!(
                "drawdown_guard needs 0 < restore_at < cut_at < 1 (got restore_at {}, cut_at {})",
                self.restore_at, self.cut_at
            ));
        }
        if self.scale < Decimal::ZERO || self.scale >= Decimal::ONE {
            return Err(format!(
                "drawdown_guard scale must be in [0, 1) (got {})",
                self.scale
            ));
        }
        let symbol = &self.safe_symbol;
        if symbol.is_empty() || !symbol.chars().all(|c| c.is_ascii_uppercase() || c == '.') {
            return Err(format!(
                "drawdown_guard safe_symbol must be a ticker like \"BIL\" (got {symbol:?})"
            ));
        }
        Ok(())
    }

    /// Walks a chronological series of closing values (any positive scale, e.g.
    /// a base-100 index) and reports where the guard stands at the last one.
    /// Engages when a close is `cut_at` or more below the running peak; once
    /// engaged, stays engaged until a close is within `restore_at` of the peak.
    /// `None` when the series has no usable value.
    pub fn read(&self, closes: &[f64]) -> Option<GuardReading> {
        let mut peak = f64::NEG_INFINITY;
        let mut reading = None;
        let mut engaged = false;
        for &value in closes {
            if !value.is_finite() || value <= 0.0 {
                continue;
            }
            peak = peak.max(value);
            let drawdown = value / peak - 1.0;
            engaged = if engaged {
                drawdown < -self.restore_at - LINE_TOLERANCE
            } else {
                drawdown <= -self.cut_at + LINE_TOLERANCE
            };
            reading = Some(GuardReading { drawdown, engaged });
        }
        reading
    }

    /// Scales every weight except the safe symbol and cash by `scale` and moves
    /// the difference into the safe symbol, so the total weight is unchanged.
    pub fn apply(&self, target: &TargetAllocation) -> TargetAllocation {
        let mut out: BTreeMap<String, Decimal> = BTreeMap::new();
        let mut freed = Decimal::ZERO;
        for (symbol, weight) in &target.symbols_to_percentages {
            if symbol == &self.safe_symbol || symbol == CASH {
                *out.entry(symbol.clone()).or_insert(Decimal::ZERO) += weight;
            } else {
                let kept = weight * self.scale;
                freed += weight - kept;
                if !kept.is_zero() {
                    out.insert(symbol.clone(), kept.normalize());
                }
            }
        }
        if !freed.is_zero() {
            *out.entry(self.safe_symbol.clone()).or_insert(Decimal::ZERO) += freed;
        }
        for weight in out.values_mut() {
            *weight = weight.normalize();
        }
        TargetAllocation {
            symbols_to_percentages: out,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    fn guard() -> DrawdownGuard {
        DrawdownGuard {
            cut_at: 0.30,
            restore_at: 0.20,
            scale: dec!(0.5),
            safe_symbol: "SAFE".to_string(),
        }
    }

    fn target(entries: &[(&str, Decimal)]) -> TargetAllocation {
        TargetAllocation {
            symbols_to_percentages: entries.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        }
    }

    fn engaged(closes: &[f64]) -> bool {
        guard().read(closes).unwrap().engaged
    }

    #[test]
    fn clear_above_the_cut_line() {
        let reading = guard().read(&[100.0, 120.0, 97.0]).unwrap();
        assert!(!reading.engaged);
        assert!((reading.drawdown - (97.0 / 120.0 - 1.0)).abs() < 1e-12);
    }

    #[test]
    fn engages_at_the_cut_line() {
        assert!(engaged(&[100.0, 70.0]));
        assert!(engaged(&[100.0, 69.0]));
        assert!(!engaged(&[100.0, 70.1]));
    }

    #[test]
    fn stays_engaged_inside_the_band() {
        // Cut at 69, bounced to 79 (−21%): still inside the band, still cut.
        assert!(engaged(&[100.0, 69.0, 79.0]));
    }

    #[test]
    fn restores_at_the_restore_line() {
        assert!(!engaged(&[100.0, 69.0, 80.0]));
        assert!(!engaged(&[100.0, 69.0, 90.0]));
    }

    #[test]
    fn a_band_close_without_a_prior_cut_is_clear() {
        // −28% never crossed −30%, so nothing to hold onto.
        assert!(!engaged(&[100.0, 72.0]));
    }

    #[test]
    fn can_re_engage_after_restoring() {
        assert!(engaged(&[100.0, 69.0, 81.0, 70.0]));
    }

    #[test]
    fn a_new_peak_moves_the_lines() {
        // 125 is a new high, so 87 is −30.4% from it.
        assert!(engaged(&[100.0, 125.0, 87.0]));
    }

    #[test]
    fn empty_or_unusable_series_reads_none() {
        assert!(guard().read(&[]).is_none());
        assert!(guard().read(&[f64::NAN, 0.0]).is_none());
    }

    #[test]
    fn apply_halves_risk_and_parks_the_rest() {
        let scaled = guard().apply(&target(&[
            ("AAA", dec!(0.30)),
            ("BBB", dec!(0.30)),
            ("SAFE", dec!(0.40)),
        ]));
        assert_eq!(
            scaled,
            target(&[
                ("AAA", dec!(0.15)),
                ("BBB", dec!(0.15)),
                ("SAFE", dec!(0.70)),
            ])
        );
    }

    #[test]
    fn apply_adds_the_safe_symbol_when_absent_and_keeps_the_total() {
        let scaled = guard().apply(&target(&[("AAA", dec!(0.34)), ("BBB", dec!(0.66))]));
        assert_eq!(
            scaled,
            target(&[
                ("AAA", dec!(0.17)),
                ("BBB", dec!(0.33)),
                ("SAFE", dec!(0.5)),
            ])
        );
        let total: Decimal = scaled.symbols_to_percentages.values().copied().sum();
        assert_eq!(total, Decimal::ONE);
    }

    #[test]
    fn apply_leaves_an_all_safe_book_alone() {
        let book = target(&[("SAFE", dec!(1))]);
        assert_eq!(guard().apply(&book), book);
    }

    #[test]
    fn scale_zero_drops_risk_symbols_entirely() {
        let mut g = guard();
        g.scale = Decimal::ZERO;
        let scaled = g.apply(&target(&[("AAA", dec!(0.40)), ("SAFE", dec!(0.60))]));
        assert_eq!(scaled, target(&[("SAFE", dec!(1))]));
    }

    #[test]
    fn validate_rejects_inverted_or_out_of_range_lines() {
        let mut g = guard();
        assert!(g.validate().is_ok());
        g.restore_at = 0.35;
        assert!(g.validate().is_err());
        g = guard();
        g.cut_at = 30.0; // percent instead of fraction
        assert!(g.validate().is_err());
        g = guard();
        g.scale = dec!(1);
        assert!(g.validate().is_err());
        // Spaces or lowercase would never match the ticker in a target.
        for bad in ["", " ", " SAFE", "SAFE ", "safe"] {
            g = guard();
            g.safe_symbol = bad.to_string();
            assert!(g.validate().is_err(), "{bad:?}");
        }
        g = guard();
        g.safe_symbol = "BRK.B".to_string();
        assert!(g.validate().is_ok());
    }

    #[test]
    fn parses_from_config_json() {
        let g: DrawdownGuard = serde_json::from_str(
            r#"{ "cut_at": 0.30, "restore_at": 0.20, "scale": 0.5, "safe_symbol": "SAFE" }"#,
        )
        .unwrap();
        assert_eq!(g, guard());
    }
}
