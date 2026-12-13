//! Weight application and target combination

use rust_decimal::Decimal;
use std::collections::BTreeMap;

/// Multiply every symbol weight by `weight`.
pub fn apply_weight(
    targets: &BTreeMap<String, Decimal>,
    weight: Decimal,
) -> BTreeMap<String, Decimal> {
    targets
        .iter()
        .map(|(k, v)| (k.clone(), v * weight))
        .collect()
}

/// Sum weights per symbol across all maps.
pub fn combine_targets(targets: &[BTreeMap<String, Decimal>]) -> BTreeMap<String, Decimal> {
    let mut result: BTreeMap<String, Decimal> = BTreeMap::new();
    for target in targets {
        for (symbol, value) in target {
            *result.entry(symbol.clone()).or_insert(Decimal::ZERO) += value;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    fn map(entries: &[(&str, Decimal)]) -> BTreeMap<String, Decimal> {
        entries.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    #[test]
    fn apply_weight_scales_every_entry() {
        let targets = map(&[("AAA", dec!(1.0))]);
        let weighted = apply_weight(&targets, dec!(0.24));
        assert_eq!(weighted, map(&[("AAA", dec!(0.240))]));
    }

    #[test]
    fn apply_weight_on_split_allocation() {
        let targets = map(&[("AAA", dec!(0.34)), ("BBB", dec!(0.66))]);
        let weighted = apply_weight(&targets, dec!(0.5));
        assert_eq!(weighted, map(&[("AAA", dec!(0.170)), ("BBB", dec!(0.330))]));
    }

    #[test]
    fn combine_targets_sums_overlapping_symbols() {
        let combined = combine_targets(&[
            map(&[("AAA", dec!(0.24)), ("CCC", dec!(0.10))]),
            map(&[("CCC", dec!(0.52))]),
        ]);
        assert_eq!(combined, map(&[("AAA", dec!(0.24)), ("CCC", dec!(0.62))]));
    }

    #[test]
    fn combine_targets_empty_input() {
        assert!(combine_targets(&[]).is_empty());
    }
}
