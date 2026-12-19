//! Strategy configuration: the `strategies.json` schema, validation, and loading
//!
//! Strategy logic is data, not code — the real `strategies.json` is never
//! committed; see `strategies.example.json` for the format.

use domain::guard::DrawdownGuard;
use domain::tree::{IndicatorKind, Node};
use domain::year_end::YearEndStop;
use rust_decimal::prelude::ToPrimitive;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// The whole `strategies.json` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StrategiesFile {
    /// Format version; only `1` is supported.
    pub version: u32,
    /// The strategies to run, each with a unique name.
    pub strategies: Vec<StrategyConfig>,
}

/// One strategy: its account, reporting, risk rules and allocation tree.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StrategyConfig {
    /// Unique name; also keys the strategy's stored state and schedules.
    pub name: String,
    /// Free-text description shown in reports.
    #[serde(default)]
    pub description: String,
    /// false = Alpaca paper endpoint, true = live trading.
    pub live: bool,
    /// Where the broker API key and secret are stored.
    pub credentials: Credentials,
    /// Settings for the daily account snapshot.
    #[serde(default)]
    pub snapshot: SnapshotConfig,
    /// Settings for the daily report.
    #[serde(default)]
    pub report: ReportConfig,
    /// Extra symbols to fetch bars for, beyond those derived from the tree.
    #[serde(default)]
    pub symbols: Vec<String>,
    /// When to send orders after evaluating the tree.
    #[serde(default)]
    pub rebalance: RebalancePolicy,
    /// Optional circuit breaker: scale the whole book down after a deep
    /// drawdown from peak, and back up after a partial recovery.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drawdown_guard: Option<DrawdownGuard>,
    /// Optional year-end stop: sell everything to cash on a set day each
    /// December and stay out until a resume date is given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub year_end_stop: Option<YearEndStop>,
    /// The strategy tree that turns market data into target weights.
    pub allocation: Node,
}

/// When to send orders after evaluating the tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RebalancePolicy {
    /// Rebalance to the target weights every trading day (default).
    #[default]
    Daily,
    /// Trade only when the target allocation differs from the last one
    /// applied; otherwise let held positions drift until the tree changes.
    OnChange,
}

/// Names of the stored broker credentials (never the values themselves).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Credentials {
    /// SSM parameter name (or env fallback) holding the Alpaca API key id.
    pub key_param: String,
    /// SSM parameter name (or env fallback) holding the Alpaca API secret.
    pub secret_param: String,
}

/// Settings for the daily account snapshot.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotConfig {
    /// Seed for rolling-invested accounting when no prior snapshot exists.
    /// Set this to the capital already deployed on the day you start running
    /// Drover; leave at 0 to begin accounting from a flat book.
    #[serde(default)]
    pub rolling_invested_baseline: f64,
}

/// Settings for the daily report.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReportConfig {
    /// Whether to send the report.
    #[serde(default)]
    pub enabled: bool,
    /// Addresses to send it to.
    #[serde(default)]
    pub email_to: Vec<String>,
    /// Marginal rate applied to the report's short-term capital-gains estimate.
    /// A rough planning figure for the email only — nothing here is tax advice,
    /// and no state or local rate is modelled.
    #[serde(default = "default_short_term_tax_rate")]
    pub short_term_tax_rate: f64,
    /// Marginal rate applied to long-term gains. Used by the dashboard's
    /// after-tax comparison, which models a buy-and-hold benchmark as deferring
    /// to this rate — the tax advantage the strategy's turnover gives up.
    #[serde(default = "default_long_term_tax_rate")]
    pub long_term_tax_rate: f64,
}

/// Top US federal short-term bracket, used when the config omits a rate.
fn default_short_term_tax_rate() -> f64 {
    0.37
}

/// Top US federal long-term capital-gains bracket (NIIT excluded), used when the
/// config omits a rate.
fn default_long_term_tax_rate() -> f64 {
    0.20
}

impl Default for ReportConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            email_to: Vec::new(),
            short_term_tax_rate: default_short_term_tax_rate(),
            long_term_tax_rate: default_long_term_tax_rate(),
        }
    }
}

/// Why a strategies file could not be used.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// Not valid JSON, or not the expected shape (including unknown fields).
    #[error("failed to parse strategies config: {0}")]
    Parse(#[from] serde_json::Error),
    /// Well-formed but breaks a rule, such as weights that don't sum to 1.
    #[error("invalid strategies config: {0}")]
    Invalid(String),
}

impl StrategyConfig {
    /// Symbols whose daily bars the strategy needs (indicator operands plus
    /// any explicitly configured extras).
    pub fn bar_symbols(&self) -> BTreeSet<String> {
        let mut symbols = self.allocation.indicator_symbols();
        symbols.extend(self.symbols.iter().cloned());
        symbols
    }
}

impl StrategiesFile {
    /// Parses and validates a strategies file.
    pub fn parse(json: &str) -> Result<Self, ConfigError> {
        let file: StrategiesFile = serde_json::from_str(json)?;
        file.validate()?;
        Ok(file)
    }

    /// Checks the rules JSON parsing can't: version, unique names, rate
    /// ranges, the risk rules and every node of each tree.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.version != 1 {
            return Err(ConfigError::Invalid(format!(
                "unsupported version {}",
                self.version
            )));
        }
        if self.strategies.is_empty() {
            return Err(ConfigError::Invalid("no strategies defined".to_string()));
        }
        let mut names = BTreeSet::new();
        for strategy in &self.strategies {
            if strategy.name.trim().is_empty() {
                return Err(ConfigError::Invalid("strategy with empty name".to_string()));
            }
            // The name keys stored state and schedules, so "A" and "A " must
            // not both pass as different strategies.
            if strategy.name.trim() != strategy.name {
                return Err(ConfigError::Invalid(format!(
                    "strategy name {:?} has leading or trailing spaces",
                    strategy.name
                )));
            }
            for symbol in &strategy.symbols {
                check_ticker(symbol, &strategy.name)?;
            }
            if !names.insert(&strategy.name) {
                return Err(ConfigError::Invalid(format!(
                    "duplicate strategy name {}",
                    strategy.name
                )));
            }
            // A rate is a fraction, not a percentage. Catch `37` (meaning 37%)
            // here rather than rendering "Est. tax · 3700%" in the email.
            for (field, rate) in [
                ("short_term_tax_rate", strategy.report.short_term_tax_rate),
                ("long_term_tax_rate", strategy.report.long_term_tax_rate),
            ] {
                if !rate.is_finite() || !(0.0..=1.0).contains(&rate) {
                    return Err(ConfigError::Invalid(format!(
                        "{}: {field} must be a fraction between 0 and 1 (got {rate})",
                        strategy.name
                    )));
                }
            }
            if let Some(guard) = &strategy.drawdown_guard {
                guard
                    .validate()
                    .map_err(|e| ConfigError::Invalid(format!("{}: {e}", strategy.name)))?;
            }
            if let Some(stop) = &strategy.year_end_stop {
                stop.validate()
                    .map_err(|e| ConfigError::Invalid(format!("{}: {e}", strategy.name)))?;
            }
            validate_node(&strategy.allocation, &strategy.name)?;
        }
        Ok(())
    }

    /// The strategy with this name, if any.
    pub fn strategy(&self, name: &str) -> Option<&StrategyConfig> {
        self.strategies.iter().find(|s| s.name == name)
    }
}

fn validate_node(node: &Node, strategy: &str) -> Result<(), ConfigError> {
    match node {
        Node::Weights(n) => {
            if n.weights.is_empty() {
                return Err(ConfigError::Invalid(format!(
                    "{strategy}: weights leaf must not be empty"
                )));
            }
            let sum: Decimal = n.weights.values().copied().sum();
            let sum_f = sum.to_f64().unwrap_or(0.0);
            if (sum_f - 1.0).abs() > 1e-6 {
                return Err(ConfigError::Invalid(format!(
                    "{strategy}: weights leaf must sum to 1.0, got {sum}"
                )));
            }
            for (symbol, weight) in &n.weights {
                if symbol != domain::CASH {
                    check_ticker(symbol, strategy)?;
                }
                if *weight < Decimal::ZERO {
                    return Err(ConfigError::Invalid(format!(
                        "{strategy}: negative weight for {symbol}"
                    )));
                }
            }
        }
        Node::If(n) => {
            validate_operand(&n.left, strategy)?;
            validate_operand(&n.right, strategy)?;
            validate_node(&n.then, strategy)?;
            validate_node(&n.otherwise, strategy)?;
        }
        Node::IfAny(n) => {
            if n.any.is_empty() {
                return Err(ConfigError::Invalid(format!(
                    "{strategy}: if_any requires at least one condition"
                )));
            }
            for condition in &n.any {
                validate_operand(&condition.left, strategy)?;
                validate_operand(&condition.right, strategy)?;
            }
            validate_node(&n.then, strategy)?;
            validate_node(&n.otherwise, strategy)?;
        }
        Node::Blend(n) => {
            if n.components.is_empty() {
                return Err(ConfigError::Invalid(format!(
                    "{strategy}: blend requires at least one component"
                )));
            }
            for component in &n.components {
                if component.weight <= Decimal::ZERO {
                    return Err(ConfigError::Invalid(format!(
                        "{strategy}: blend component weight must be positive"
                    )));
                }
                validate_node(&component.node, strategy)?;
            }
            // Components are added up as given, not normalized, so weights
            // that don't sum to 1 would over- or under-invest the account.
            let sum: Decimal = n.components.iter().map(|c| c.weight).sum();
            if (sum.to_f64().unwrap_or(0.0) - 1.0).abs() > 1e-6 {
                return Err(ConfigError::Invalid(format!(
                    "{strategy}: blend component weights must sum to 1.0, got {sum}"
                )));
            }
        }
        Node::InverseVol(n) => {
            if n.components.is_empty() {
                return Err(ConfigError::Invalid(format!(
                    "{strategy}: inverse_vol requires at least one component"
                )));
            }
            if n.period < 2 {
                return Err(ConfigError::Invalid(format!(
                    "{strategy}: inverse_vol period must be >= 2"
                )));
            }
            validate_history(node, strategy)?;
            for component in &n.components {
                validate_node(component, strategy)?;
            }
        }
        Node::Filter(n) => {
            if n.components.is_empty() {
                return Err(ConfigError::Invalid(format!(
                    "{strategy}: filter requires at least one component"
                )));
            }
            if n.count == 0 || n.period == 0 {
                return Err(ConfigError::Invalid(format!(
                    "{strategy}: filter count and period must be >= 1"
                )));
            }
            let ranks_returns = matches!(
                n.indicator,
                IndicatorKind::MovingAverageReturn | IndicatorKind::CumulativeReturn
            );
            if !ranks_returns && n.components.iter().any(|c| c.single_fund().is_none()) {
                return Err(ConfigError::Invalid(format!(
                    "{strategy}: filter can rank a component that isn't a single fund only by \
                     moving_average_return or cumulative_return"
                )));
            }
            validate_history(node, strategy)?;
            for component in &n.components {
                validate_node(component, strategy)?;
            }
        }
    }
    Ok(())
}

/// `inverse_vol` and `filter` read their components on earlier days, so the
/// history a node needs stacks up through the nesting; it has to fit in the
/// default bar fetch.
fn validate_history(node: &Node, strategy: &str) -> Result<(), ConfigError> {
    let needed = node.history_needed();
    if needed > 250 {
        return Err(ConfigError::Invalid(format!(
            "{strategy}: an inverse_vol or filter reads {needed} days of history, more than \
             the fetched ~252 bars"
        )));
    }
    Ok(())
}

/// A ticker is uppercase letters and dots (`BRK.B`), the same rule the drawdown
/// guard and year-end stop apply: anything else would never match the
/// broker's symbols.
fn check_ticker(symbol: &str, strategy: &str) -> Result<(), ConfigError> {
    if symbol.is_empty() || !symbol.chars().all(|c| c.is_ascii_uppercase() || c == '.') {
        return Err(ConfigError::Invalid(format!(
            "{strategy}: {symbol:?} is not a ticker like \"SPY\""
        )));
    }
    Ok(())
}

fn validate_operand(operand: &domain::tree::Operand, strategy: &str) -> Result<(), ConfigError> {
    use domain::tree::Operand;
    if let Operand::Indicator {
        indicator,
        symbol,
        period,
    } = operand
    {
        check_ticker(symbol, strategy)?;
        let needs_positive_period = !matches!(indicator, IndicatorKind::Close);
        if needs_positive_period && *period == 0 {
            return Err(ConfigError::Invalid(format!(
                "{strategy}: {symbol} indicator period must be >= 1"
            )));
        }
        // The default bar fetch covers ~1 trading year (~252 bars).
        if *period > 250 {
            return Err(ConfigError::Invalid(format!(
                "{strategy}: {symbol} period {period} exceeds fetched history (~252 bars)"
            )));
        }
    }
    Ok(())
}

/// Loads the strategies file from `STRATEGY_CONFIG_PATH`, defaulting to
/// `strategies.json` next to the executable's working directory. In Lambda the
/// gitignored file is bundled into the deployment asset at deploy time, so
/// strategy logic never lives in source control.
pub fn load() -> anyhow::Result<StrategiesFile> {
    let path =
        std::env::var("STRATEGY_CONFIG_PATH").unwrap_or_else(|_| "strategies.json".to_string());
    let json = std::fs::read_to_string(&path)
        .map_err(|e| anyhow::anyhow!("failed to read strategies config {path}: {e}"))?;
    Ok(StrategiesFile::parse(&json)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALID: &str = r#"
    {
      "version": 1,
      "strategies": [
        {
          "name": "Example",
          "description": "Generic trend follower",
          "live": false,
          "credentials": {
            "key_param": "/drover/example/alpaca-key",
            "secret_param": "/drover/example/alpaca-secret"
          },
          "snapshot": { "rolling_invested_baseline": 10000.0 },
          "report": { "enabled": true, "email_to": ["me@example.com"] },
          "allocation": {
            "type": "if",
            "left": { "indicator": "close", "symbol": "AAA", "period": 0 },
            "op": ">",
            "right": { "indicator": "sma", "symbol": "AAA", "period": 200 },
            "then": { "type": "weights", "weights": { "AAA": 1.0 } },
            "else": { "type": "weights", "weights": { "SAFE": 1.0 } }
          }
        }
      ]
    }"#;

    #[test]
    fn parses_valid_config() {
        let file = StrategiesFile::parse(VALID).unwrap();
        assert_eq!(file.strategies.len(), 1);
        let s = &file.strategies[0];
        assert_eq!(s.name, "Example");
        assert!(!s.live);
        assert_eq!(s.snapshot.rolling_invested_baseline, 10000.0);
        assert_eq!(s.report.email_to, vec!["me@example.com"]);
        // Omitted rates fall back to the federal short- and long-term defaults.
        assert!((s.report.short_term_tax_rate - 0.37).abs() < 1e-9);
        assert!((s.report.long_term_tax_rate - 0.20).abs() < 1e-9);
        assert_eq!(s.bar_symbols(), BTreeSet::from(["AAA".to_string()]));
    }

    #[test]
    fn tax_rate_given_as_a_percentage_is_rejected() {
        // The classic misread: "37" for 37%, which would render "Est. tax · 3700%".
        let json = VALID.replace(
            r#""email_to": ["me@example.com"]"#,
            r#""email_to": ["me@example.com"], "short_term_tax_rate": 37"#,
        );
        let err = StrategiesFile::parse(&json).unwrap_err().to_string();
        assert!(err.contains("short_term_tax_rate"), "{err}");
    }

    #[test]
    fn negative_tax_rate_is_rejected() {
        let json = VALID.replace(
            r#""email_to": ["me@example.com"]"#,
            r#""email_to": ["me@example.com"], "short_term_tax_rate": -0.1"#,
        );
        assert!(StrategiesFile::parse(&json).is_err());
    }

    #[test]
    fn extra_symbols_are_added_to_bar_symbols() {
        let mut file = StrategiesFile::parse(VALID).unwrap();
        file.strategies[0].symbols.push("BBB".to_string());
        assert_eq!(
            file.strategies[0].bar_symbols(),
            BTreeSet::from(["AAA".to_string(), "BBB".to_string()])
        );
    }

    #[test]
    fn rebalance_policy_defaults_to_daily() {
        let file = StrategiesFile::parse(VALID).unwrap();
        assert_eq!(file.strategies[0].rebalance, RebalancePolicy::Daily);
    }

    #[test]
    fn rebalance_policy_parses_on_change() {
        let json = VALID.replace(
            "\"live\": false,",
            "\"live\": false, \"rebalance\": \"on_change\",",
        );
        let file = StrategiesFile::parse(&json).unwrap();
        assert_eq!(file.strategies[0].rebalance, RebalancePolicy::OnChange);
    }

    #[test]
    fn rebalance_policy_rejects_unknown_value() {
        let json = VALID.replace(
            "\"live\": false,",
            "\"live\": false, \"rebalance\": \"weekly\",",
        );
        assert!(StrategiesFile::parse(&json).is_err());
    }

    #[test]
    fn rejects_unknown_top_level_field() {
        let json = VALID.replace("\"version\": 1,", "\"version\": 1, \"bogus\": true,");
        assert!(StrategiesFile::parse(&json).is_err());
    }

    #[test]
    fn rejects_unsupported_version() {
        let json = VALID.replace("\"version\": 1", "\"version\": 2");
        assert!(matches!(
            StrategiesFile::parse(&json),
            Err(ConfigError::Invalid(_))
        ));
    }

    #[test]
    fn rejects_leaf_weights_not_summing_to_one() {
        let json = VALID.replace(r#"{ "AAA": 1.0 }"#, r#"{ "AAA": 0.5, "BBB": 0.2 }"#);
        let err = StrategiesFile::parse(&json).unwrap_err();
        assert!(err.to_string().contains("sum to 1.0"), "{err}");
    }

    #[test]
    fn accepts_split_leaf_that_sums_to_one() {
        let json = VALID.replace(r#"{ "AAA": 1.0 }"#, r#"{ "AAA": 0.34, "BBB": 0.66 }"#);
        assert!(StrategiesFile::parse(&json).is_ok());
    }

    #[test]
    fn rejects_zero_period_for_lookback_indicators() {
        let json = VALID.replace(
            r#"{ "indicator": "sma", "symbol": "AAA", "period": 200 }"#,
            r#"{ "indicator": "sma", "symbol": "AAA", "period": 0 }"#,
        );
        assert!(StrategiesFile::parse(&json).is_err());
    }

    #[test]
    fn rejects_period_beyond_fetched_history() {
        let json = VALID.replace(
            r#"{ "indicator": "sma", "symbol": "AAA", "period": 200 }"#,
            r#"{ "indicator": "sma", "symbol": "AAA", "period": 300 }"#,
        );
        assert!(StrategiesFile::parse(&json).is_err());
    }

    /// VALID with its `then` leaf swapped for `node`.
    fn with_then(node: &str) -> String {
        let json = VALID.replace(
            r#""then": { "type": "weights", "weights": { "AAA": 1.0 } }"#,
            &format!(r#""then": {node}"#),
        );
        assert_ne!(json, VALID);
        json
    }

    const SWITCH: &str = r#"{ "type": "if",
        "left": { "indicator": "rsi", "symbol": "BBB", "period": 10 }, "op": "<", "right": { "const": 30 },
        "then": { "type": "weights", "weights": { "CCC": 1.0 } },
        "else": { "type": "weights", "weights": { "SAFE": 1.0 } } }"#;

    #[test]
    fn accepts_inverse_vol_and_filter() {
        let json = with_then(&format!(
            r#"{{ "type": "inverse_vol", "period": 20, "components": [
                 {{ "type": "weights", "weights": {{ "AAA": 1.0 }} }},
                 {{ "type": "filter", "select": "top", "count": 1,
                    "indicator": "moving_average_return", "period": 10,
                    "components": [ {SWITCH}, {{ "type": "weights", "weights": {{ "DDD": 1.0 }} }} ] }} ] }}"#
        ));
        let file = StrategiesFile::parse(&json).unwrap();
        // The funds the look-backs price are fetched.
        let symbols = file.strategies[0].bar_symbols();
        for s in ["AAA", "CCC", "SAFE", "DDD", "BBB"] {
            assert!(symbols.contains(s), "{s} missing");
        }
    }

    #[test]
    fn filter_ranking_a_sub_strategy_by_rsi_is_rejected() {
        let json = with_then(&format!(
            r#"{{ "type": "filter", "select": "top", "count": 1, "indicator": "rsi", "period": 10,
                  "components": [ {SWITCH}, {{ "type": "weights", "weights": {{ "DDD": 1.0 }} }} ] }}"#
        ));
        assert!(StrategiesFile::parse(&json).is_err());
    }

    #[test]
    fn filter_ranking_single_funds_by_rsi_is_accepted() {
        let json = with_then(
            r#"{ "type": "filter", "select": "bottom", "count": 1, "indicator": "rsi", "period": 15,
                 "components": [ { "type": "weights", "weights": { "EEE": 1.0 } },
                                 { "type": "weights", "weights": { "FFF": 1.0 } } ] }"#,
        );
        assert!(StrategiesFile::parse(&json).is_ok());
    }

    #[test]
    fn inverse_vol_needs_two_days_and_a_component() {
        for bad in [
            r#"{ "type": "inverse_vol", "period": 1, "components": [ { "type": "weights", "weights": { "AAA": 1.0 } } ] }"#,
            r#"{ "type": "inverse_vol", "period": 20, "components": [] }"#,
        ] {
            assert!(StrategiesFile::parse(&with_then(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn nested_look_backs_beyond_fetched_history_are_rejected() {
        // 150 + 1 days of inverse vol over a 120-day SMA reads ~271 days.
        let json = with_then(
            r#"{ "type": "inverse_vol", "period": 150, "components": [
                 { "type": "if",
                   "left": { "indicator": "sma", "symbol": "AAA", "period": 120 }, "op": ">", "right": { "const": 0 },
                   "then": { "type": "weights", "weights": { "AAA": 1.0 } },
                   "else": { "type": "weights", "weights": { "SAFE": 1.0 } } } ] }"#,
        );
        assert!(StrategiesFile::parse(&json).is_err());
    }

    #[test]
    fn the_example_file_parses() {
        let file = StrategiesFile::parse(include_str!("../../../strategies.example.json")).unwrap();
        assert!(
            !file.strategies[0].live,
            "the example must stay on the paper endpoint"
        );
    }

    #[test]
    fn rejects_a_blend_whose_weights_do_not_sum_to_one() {
        let blend = |a: &str, b: &str| {
            with_then(&format!(
                r#"{{ "type": "blend", "components": [
                     {{ "weight": {a}, "node": {{ "type": "weights", "weights": {{ "AAA": 1.0 }} }} }},
                     {{ "weight": {b}, "node": {{ "type": "weights", "weights": {{ "BBB": 1.0 }} }} }} ] }}"#
            ))
        };
        assert!(StrategiesFile::parse(&blend("0.6", "0.4")).is_ok());
        assert!(StrategiesFile::parse(&blend("0.6", "0.6")).is_err());
        assert!(StrategiesFile::parse(&blend("0.3", "0.3")).is_err());
    }

    #[test]
    fn rejects_symbols_that_are_not_tickers() {
        for bad in ["aaa", " AAA", "AAA ", ""] {
            let leaf = VALID.replace(r#"{ "AAA": 1.0 }"#, &format!(r#"{{ "{bad}": 1.0 }}"#));
            assert!(StrategiesFile::parse(&leaf).is_err(), "leaf {bad:?}");
            let operand = VALID.replace(
                r#""indicator": "sma", "symbol": "AAA""#,
                &format!(r#""indicator": "sma", "symbol": "{bad}""#),
            );
            assert!(StrategiesFile::parse(&operand).is_err(), "operand {bad:?}");
            let extra = VALID.replace(
                r#""live": false,"#,
                &format!(r#""live": false, "symbols": ["{bad}"],"#),
            );
            assert!(StrategiesFile::parse(&extra).is_err(), "extra {bad:?}");
        }
        // Dots and cash are fine.
        let ok = VALID.replace(r#"{ "AAA": 1.0 }"#, r#"{ "BRK.B": 0.5, "CASH": 0.5 }"#);
        assert!(StrategiesFile::parse(&ok).is_ok());
    }

    #[test]
    fn rejects_a_name_with_surrounding_spaces() {
        let json = VALID.replace(r#""name": "Example""#, r#""name": "Example ""#);
        assert!(StrategiesFile::parse(&json).is_err());
    }

    #[test]
    fn rejects_duplicate_strategy_names() {
        let file: StrategiesFile = serde_json::from_str(VALID).unwrap();
        let mut doubled = file.clone();
        doubled.strategies.push(file.strategies[0].clone());
        assert!(doubled.validate().is_err());
    }

    #[test]
    fn drawdown_guard_is_optional_and_parses_when_present() {
        let file = StrategiesFile::parse(VALID).unwrap();
        assert!(file.strategies[0].drawdown_guard.is_none());

        let json = VALID.replace(
            r#""allocation": {"#,
            r#""drawdown_guard": { "cut_at": 0.30, "restore_at": 0.20, "scale": 0.5, "safe_symbol": "SAFE" },
          "allocation": {"#,
        );
        let file = StrategiesFile::parse(&json).unwrap();
        let guard = file.strategies[0].drawdown_guard.as_ref().unwrap();
        assert_eq!(guard.safe_symbol, "SAFE");
        assert!((guard.cut_at - 0.30).abs() < 1e-12);
    }

    #[test]
    fn year_end_stop_is_optional_and_validated() {
        let file = StrategiesFile::parse(VALID).unwrap();
        assert!(file.strategies[0].year_end_stop.is_none());

        let with = |block: &str| {
            VALID.replace(
                r#""allocation": {"#,
                &format!("\"year_end_stop\": {block},\n          \"allocation\": {{"),
            )
        };
        let file = StrategiesFile::parse(&with(
            r#"{ "sell_on": "12-22", "first_year": 2026, "resume_on": "2027-01-04" }"#,
        ))
        .unwrap();
        let stop = file.strategies[0].year_end_stop.as_ref().unwrap();
        assert_eq!(stop.sell_on, "12-22");
        assert!(stop.read("2026-12-22").active);

        assert!(
            StrategiesFile::parse(&with(r#"{ "sell_on": "12-22", "first_year": 2026 }"#)).is_ok()
        );
        assert!(
            StrategiesFile::parse(&with(r#"{ "sell_on": "Dec 22", "first_year": 2026 }"#)).is_err()
        );
        assert!(StrategiesFile::parse(&with(r#"{ "sell_on": "12-22" }"#)).is_err());

        // Parking a quarter of the year's gain in cash and the rest in SAFE.
        let file = StrategiesFile::parse(&with(
            r#"{ "sell_on": "12-22", "first_year": 2026, "park_in": "SAFE", "cash_share_of_gain": 0.25 }"#,
        ))
        .unwrap();
        let stop = file.strategies[0].year_end_stop.as_ref().unwrap();
        assert_eq!(stop.park_in.as_deref(), Some("SAFE"));
        assert_eq!(stop.cash_to_keep(40_000.0, 150_000.0), 10_000.0);
        assert!(StrategiesFile::parse(&with(
            r#"{ "sell_on": "12-22", "first_year": 2026, "cash_share_of_gain": 0.25 }"#
        ))
        .is_err());
        assert!(StrategiesFile::parse(&with(
            r#"{ "sell_on": "12-22", "first_year": 2026, "park_in": "SAFE", "cash_share_of_gain": 2 }"#
        ))
        .is_err());
    }

    #[test]
    fn drawdown_guard_given_in_percent_is_rejected() {
        let json = VALID.replace(
            r#""allocation": {"#,
            r#""drawdown_guard": { "cut_at": 30, "restore_at": 20, "scale": 0.5, "safe_symbol": "SAFE" },
          "allocation": {"#,
        );
        assert!(StrategiesFile::parse(&json).is_err());
    }

    #[test]
    fn strategy_lookup_by_name() {
        let file = StrategiesFile::parse(VALID).unwrap();
        assert!(file.strategy("Example").is_some());
        assert!(file.strategy("Nope").is_none());
    }
}
