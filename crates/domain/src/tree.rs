//! The JSON strategy DSL: a tagged-union decision tree that evaluates to a [`TargetAllocation`].
//!
//! A strategy is a [`Node`]. Gates (`if`, `if_any`) compare indicator values and
//! pick a branch, `blend` mixes sub-trees by weight, and `weights` leaves say what
//! to hold. [`Node::evaluate`] walks the tree against daily bars;
//! [`Node::evaluate_traced`] also records the path it took.
//!
//! The tree checks only that it can compute what it's asked: every symbol it
//! measures has bars, and enough of them. It doesn't check that weights add up
//! to 1, in a leaf or across a blend, or that periods are sensible (a period of
//! 0 gives `NaN`, and a huge one can overflow `min_bars`). Loading a strategy
//! validates both.

use crate::allocation::{apply_weight, combine_targets};
use crate::indicators;
use crate::lookback::Lookback;
use crate::model::{AggregateBar, BarsBySymbol, TargetAllocation, CASH};
use rust_decimal::prelude::FromPrimitive;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// One node of a strategy tree, tagged by its `"type"` field in JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Node {
    Weights(WeightsNode),
    If(IfNode),
    IfAny(IfAnyNode),
    Blend(BlendNode),
    InverseVol(InverseVolNode),
    Filter(FilterNode),
}

/// A leaf: hold these symbols at these weights. Returned as written; the tree
/// doesn't check that they sum to 1.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightsNode {
    pub weights: BTreeMap<String, Decimal>,
}

/// A gate on one comparison: `then` if `left op right` holds, `else` if not.
/// A failed indicator doesn't stop the walk. `NaN` never compares true, so it
/// takes `else`; an infinity compares like a huge number, so `inf > x` holds
/// and takes `then`. Either way the trace marks it (see
/// [`TraceCondition::is_degenerate`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IfNode {
    pub left: Operand,
    pub op: Comparator,
    pub right: Operand,
    pub then: Box<Node>,
    #[serde(rename = "else")]
    pub otherwise: Box<Node>,
}

/// A gate on several comparisons: `then` if any one holds. Every condition is
/// resolved even after one already holds, so the trace shows them all, and an
/// error in a later condition (a missing symbol, say) fails the evaluation even
/// when an earlier one already decided the branch.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IfAnyNode {
    pub any: Vec<Condition>,
    pub then: Box<Node>,
    #[serde(rename = "else")]
    pub otherwise: Box<Node>,
}

/// Evaluates each component, scales its weights by the component's weight, and
/// sums the results per symbol. Component weights aren't checked to sum to 1.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlendNode {
    pub components: Vec<Component>,
}

/// Weights each component in inverse proportion to the volatility of its daily
/// returns over the last `period` trading days, so calmer components get more.
///
/// Volatility is the population standard deviation of those returns. A
/// single-fund `weights` leaf earns its fund's returns; any other component
/// earns, each day, what it would have held as of the close before, so its
/// history comes from evaluating it as of every one of those days. A component
/// whose volatility is zero or can't be computed gets no weight; if none can,
/// they split equally.
///
/// On the earlier days it looks back over, an indicator without enough history
/// is `NaN` (its comparison is false) rather than an error. A fund with no bar
/// on one of those days keeps its last close (0% that day), and a nested
/// `filter` that picked nothing that day counts as unknown, not as flat.
///
/// ```json
/// { "type": "inverse_vol", "period": 20, "components": [
///     { "type": "weights", "weights": { "AAA": 1.0 } },
///     { "type": "weights", "weights": { "BBB": 1.0 } } ] }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InverseVolNode {
    pub period: usize,
    pub components: Vec<Node>,
}

/// Holds, in equal parts, the `count` components that rank highest (`top`) or
/// lowest (`bottom`) on one indicator.
///
/// A single-fund `weights` leaf is ranked on its fund's bars, so any indicator
/// works. Any other component is ranked on the daily returns it would have
/// earned (see [`InverseVolNode`]), which supports `moving_average_return` and
/// `cumulative_return`; ranking a sub-strategy by anything else is
/// [`EvalError::Unsupported`]. A component whose value can't be computed
/// (too little history, for instance) is left out, today as on earlier days,
/// and if none can be computed the filter holds nothing: an empty allocation.
/// On a tie, `top` prefers the later component and `bottom` the earlier one.
/// Returns over days a fund has no bar, and over days a nested `filter`
/// picked nothing, are handled as described on [`InverseVolNode`].
///
/// ```json
/// { "type": "filter", "select": "top", "count": 2,
///   "indicator": "cumulative_return", "period": 20, "components": [
///     { "type": "weights", "weights": { "AAA": 1.0 } },
///     { "type": "weights", "weights": { "BBB": 1.0 } },
///     { "type": "weights", "weights": { "CCC": 1.0 } } ] }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilterNode {
    pub select: Select,
    pub count: usize,
    pub indicator: IndicatorKind,
    pub period: usize,
    pub components: Vec<Node>,
}

/// Which end of a [`FilterNode`]'s ranking it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Select {
    Top,
    Bottom,
}

/// One weighted part of a [`BlendNode`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Component {
    pub weight: Decimal,
    pub node: Box<Node>,
}

/// One comparison inside an [`IfAnyNode`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Condition {
    pub left: Operand,
    pub op: Comparator,
    pub right: Operand,
}

/// How a gate compares its operands. Strict only: `>` and `<`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Comparator {
    #[serde(rename = ">")]
    GreaterThan,
    #[serde(rename = "<")]
    LessThan,
}

impl Comparator {
    pub(crate) fn compare(&self, left: f64, right: f64) -> bool {
        match self {
            Comparator::GreaterThan => left > right,
            Comparator::LessThan => left < right,
        }
    }

    /// The comparator as written in JSON and shown in traces.
    pub fn symbol(&self) -> &'static str {
        match self {
            Comparator::GreaterThan => ">",
            Comparator::LessThan => "<",
        }
    }
}

/// One side of a comparison: an indicator on a symbol, or a fixed number
/// (`{ "const": 90 }`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Operand {
    Indicator {
        indicator: IndicatorKind,
        symbol: String,
        /// Lookback period; for `close` this is the bar offset (0 = today).
        period: usize,
    },
    Const {
        #[serde(rename = "const")]
        value: f64,
    },
}

/// The indicators an operand can use; each maps to a function in
/// [`crate::indicators`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndicatorKind {
    Sma,
    Rsi,
    Roc,
    Close,
    CumulativeReturn,
    MovingAverageReturn,
}

impl IndicatorKind {
    /// Minimum number of bars needed to compute the indicator for `period`.
    pub fn min_bars(&self, period: usize) -> usize {
        match self {
            IndicatorKind::Sma => period,
            // RSI smooths the entire history; it only needs a non-empty series,
            // but a meaningful value wants at least `period` steps.
            IndicatorKind::Rsi => 2,
            IndicatorKind::Roc | IndicatorKind::CumulativeReturn => period + 1,
            IndicatorKind::Close => period + 1,
            IndicatorKind::MovingAverageReturn => period + 1,
        }
    }

    fn title(&self, symbol: &str, period: usize) -> String {
        match self {
            IndicatorKind::Sma => format!("{symbol} SMA{period}"),
            IndicatorKind::Rsi => format!("{symbol} RSI{period}"),
            IndicatorKind::Roc => format!("{symbol} ROC{period}"),
            IndicatorKind::Close => format!("{symbol} Close"),
            IndicatorKind::CumulativeReturn => format!("{symbol} CumulativeReturn{period}"),
            IndicatorKind::MovingAverageReturn => format!("{symbol} MovingAverageReturn{period}"),
        }
    }

    pub(crate) fn compute(&self, bars: &[AggregateBar], period: usize) -> f64 {
        match self {
            IndicatorKind::Sma => indicators::sma(bars, period),
            IndicatorKind::Rsi => indicators::rsi(bars, period),
            IndicatorKind::Roc => indicators::roc(bars, period),
            IndicatorKind::Close => indicators::close(bars, period),
            IndicatorKind::CumulativeReturn => indicators::cumulative_return(bars, period),
            IndicatorKind::MovingAverageReturn => indicators::moving_average_return(bars, period),
        }
    }
}

/// Why a tree couldn't be evaluated against the bars it was given.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum EvalError {
    #[error("no bars available for symbol {symbol}")]
    MissingSymbol { symbol: String },
    #[error("not enough bars for {title}: need {needed}, have {available}")]
    InsufficientBars {
        title: String,
        needed: usize,
        available: usize,
    },
    /// A combination the evaluator can't compute, such as a `filter` ranking a
    /// sub-strategy by an indicator that needs a single fund's prices.
    #[error("{0}")]
    Unsupported(String),
}

/// An operand's computed value and its display title ("AAA RSI10", "Fixed Value").
#[derive(Debug, Clone)]
pub struct ResolvedOperand {
    pub value: f64,
    pub title: String,
}

/// One resolved comparison from the path the evaluator actually walked.
///
/// `left`/`right` are the display titles the operands already carry ("AAA
/// RSI10", "Fixed Value"), so a rendered trace reads as the sentence the
/// strategy is expressing: `AAA RSI10 72.4 > 80 — false`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceCondition {
    pub left: String,
    /// `None` when the indicator produced NaN or an infinity — a zero prior
    /// close makes `roc` divide by zero, for instance. Worth representing
    /// rather than smuggling through: every comparison against NaN is `false`,
    /// and an infinity wins every `>`, so a broken indicator silently picks a
    /// branch and looks like a deliberate decision. It is also the only encoding `serde_json` can
    /// round-trip, since it writes a bare NaN as `null` and then refuses to
    /// read it back as an `f64`.
    pub left_value: Option<f64>,
    pub op: String,
    pub right: String,
    pub right_value: Option<f64>,
    pub holds: bool,
}

/// Non-finite indicator output, made explicit. See [`TraceCondition::left_value`].
fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

impl TraceCondition {
    fn new(left: &ResolvedOperand, op: Comparator, right: &ResolvedOperand) -> Self {
        Self {
            left: left.title.clone(),
            left_value: finite(left.value),
            op: op.symbol().to_string(),
            right: right.title.clone(),
            right_value: finite(right.value),
            // Compared on the raw values, so `holds` always reflects the branch
            // the evaluator actually took.
            holds: op.compare(left.value, right.value),
        }
    }

    /// True when either side failed to compute, which makes `holds` misleading:
    /// it came from a NaN or an infinity, not from the market.
    pub fn is_degenerate(&self) -> bool {
        self.left_value.is_none() || self.right_value.is_none()
    }

    /// The operator log line. Emitted from the trace rather than alongside it so
    /// the two can't drift apart.
    fn log(&self) {
        let show = |value: Option<f64>| match value {
            Some(v) => indicators::trim_decimals(v, 6),
            None => "n/a".to_string(),
        };
        tracing::info!(
            "{}: {} {} {}: {} => {}",
            self.left,
            show(self.left_value),
            self.op,
            self.right,
            show(self.right_value),
            self.holds,
        );
    }
}

/// A single stop on the walk from the root of the tree to the allocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TraceStep {
    /// A gate and the branch it sent us down. `any` distinguishes `if_any`
    /// (where one true condition is enough) from a plain `if`.
    Gate {
        conditions: Vec<TraceCondition>,
        any: bool,
        taken: bool,
    },
    /// A weighted component of a blend, marking the sub-walk that follows.
    Component { weight: Decimal },
    /// A leaf, with the weights it contributed.
    Leaf { weights: BTreeMap<String, Decimal> },
}

/// The evaluated path, in the order it was walked.
///
/// Flat rather than nested: the question this answers is "how did today's
/// allocation come about", and that reads better as a short list of steps than
/// as a tree the reader has to navigate.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Trace {
    pub steps: Vec<TraceStep>,
}

impl Trace {
    /// True when nothing was walked.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }
}

impl Operand {
    /// Computes the operand's value from `bars`, checking first that the symbol
    /// has bars and enough of them for the indicator.
    pub fn resolve(&self, bars: &BarsBySymbol) -> Result<ResolvedOperand, EvalError> {
        match self {
            Operand::Const { value } => Ok(ResolvedOperand {
                value: *value,
                title: "Fixed Value".to_string(),
            }),
            Operand::Indicator {
                indicator,
                symbol,
                period,
            } => {
                let series = bars.get(symbol).ok_or_else(|| EvalError::MissingSymbol {
                    symbol: symbol.clone(),
                })?;
                let title = indicator.title(symbol, *period);
                let needed = indicator.min_bars(*period);
                if series.len() < needed {
                    return Err(EvalError::InsufficientBars {
                        title,
                        needed,
                        available: series.len(),
                    });
                }
                let value = indicator.compute(series, *period);
                tracing::info!("{title}: {}", indicators::trim_decimals(value, 5));
                Ok(ResolvedOperand { value, title })
            }
        }
    }
}

impl Node {
    /// Evaluate the tree against daily bars.
    pub fn evaluate(&self, bars: &BarsBySymbol) -> Result<TargetAllocation, EvalError> {
        self.evaluate_traced(bars).map(|(allocation, _)| allocation)
    }

    /// Evaluate, and also return the path walked to get there.
    ///
    /// The indicator values behind an allocation were always computed — they
    /// were just formatted into log lines and dropped. This keeps them, so the
    /// dashboard can answer "why am I holding this?" without re-deriving
    /// anything or second-guessing what the strategy did.
    pub fn evaluate_traced(
        &self,
        bars: &BarsBySymbol,
    ) -> Result<(TargetAllocation, Trace), EvalError> {
        let mut trace = Trace::default();
        let mut lookback = None;
        let allocation = self.walk(bars, &mut trace, &mut lookback)?;
        Ok((allocation, trace))
    }

    /// `lookback` is built the first time an `inverse_vol` or `filter` node needs
    /// to look at earlier days, then shared by every such node in the walk.
    fn walk<'a>(
        &self,
        bars: &'a BarsBySymbol,
        trace: &mut Trace,
        lookback: &mut Option<Lookback<'a>>,
    ) -> Result<TargetAllocation, EvalError> {
        match self {
            Node::Weights(WeightsNode { weights }) => {
                tracing::info!("Reached leaf node with target allocation: {weights:?}");
                trace.steps.push(TraceStep::Leaf {
                    weights: weights.clone(),
                });
                Ok(TargetAllocation {
                    symbols_to_percentages: weights.clone(),
                })
            }
            Node::If(IfNode {
                left,
                op,
                right,
                then,
                otherwise,
            }) => {
                let condition =
                    TraceCondition::new(&left.resolve(bars)?, *op, &right.resolve(bars)?);
                condition.log();
                let taken = condition.holds;
                trace.steps.push(TraceStep::Gate {
                    conditions: vec![condition],
                    any: false,
                    taken,
                });
                if taken {
                    then.walk(bars, trace, lookback)
                } else {
                    otherwise.walk(bars, trace, lookback)
                }
            }
            Node::IfAny(IfAnyNode {
                any,
                then,
                otherwise,
            }) => {
                // Every condition is resolved (and logged) even after one is
                // already true. `any` short-circuits only the comparison — and
                // the trace wants them all regardless, since "the other three
                // were nowhere near" is part of the answer.
                let mut conditions = Vec::with_capacity(any.len());
                for condition in any {
                    let resolved = TraceCondition::new(
                        &condition.left.resolve(bars)?,
                        condition.op,
                        &condition.right.resolve(bars)?,
                    );
                    resolved.log();
                    conditions.push(resolved);
                }
                let taken = conditions.iter().any(|c| c.holds);
                trace.steps.push(TraceStep::Gate {
                    conditions,
                    any: true,
                    taken,
                });
                if taken {
                    then.walk(bars, trace, lookback)
                } else {
                    otherwise.walk(bars, trace, lookback)
                }
            }
            Node::Blend(BlendNode { components }) => {
                let mut weighted = Vec::with_capacity(components.len());
                for component in components {
                    trace.steps.push(TraceStep::Component {
                        weight: component.weight,
                    });
                    let result = component.node.walk(bars, trace, lookback)?;
                    tracing::info!(
                        "Applying weight {} to {:?}",
                        component.weight,
                        result.symbols_to_percentages
                    );
                    weighted.push(apply_weight(
                        &result.symbols_to_percentages,
                        component.weight,
                    ));
                }
                let combined = combine_targets(&weighted);
                tracing::info!("Combined targets after applying weights: {combined:?}");
                Ok(TargetAllocation {
                    symbols_to_percentages: combined,
                })
            }
            Node::InverseVol(n) => {
                let weights = lookback
                    .get_or_insert_with(|| Lookback::new(bars))
                    .inverse_vol_weights(n, 0)?;
                tracing::info!(
                    "Inverse volatility over {} days: weights {weights:?}",
                    n.period
                );
                let parts: Vec<(&Node, Decimal)> = n
                    .components
                    .iter()
                    .zip(weights)
                    .filter(|(_, w)| *w > 0.0)
                    .map(|(c, w)| (c, Decimal::from_f64(w).unwrap_or(Decimal::ZERO)))
                    .collect();
                Self::walk_parts(&parts, bars, trace, lookback)
            }
            Node::Filter(n) => {
                let picked = lookback
                    .get_or_insert_with(|| Lookback::new(bars))
                    .filter_picks(n, 0)?;
                tracing::info!(
                    "Filter {:?} {} by {:?} {}: picked components {picked:?}",
                    n.select,
                    n.count,
                    n.indicator,
                    n.period
                );
                let parts: Vec<(&Node, Decimal)> = match picked.len() {
                    0 => Vec::new(),
                    k => {
                        let weight = Decimal::ONE / Decimal::from(k as u64);
                        picked.iter().map(|&i| (&n.components[i], weight)).collect()
                    }
                };
                Self::walk_parts(&parts, bars, trace, lookback)
            }
        }
    }

    /// Today's allocation for weighted components, marked in the trace the way
    /// a blend's are.
    fn walk_parts<'a>(
        parts: &[(&Node, Decimal)],
        bars: &'a BarsBySymbol,
        trace: &mut Trace,
        lookback: &mut Option<Lookback<'a>>,
    ) -> Result<TargetAllocation, EvalError> {
        let mut weighted = Vec::with_capacity(parts.len());
        for (node, weight) in parts {
            trace.steps.push(TraceStep::Component { weight: *weight });
            let result = node.walk(bars, trace, lookback)?;
            weighted.push(apply_weight(&result.symbols_to_percentages, *weight));
        }
        Ok(TargetAllocation {
            symbols_to_percentages: combine_targets(&weighted),
        })
    }

    /// The one fund this node holds, when it is a `weights` leaf that puts
    /// everything in a single fund.
    pub fn single_fund(&self) -> Option<&str> {
        match self {
            Node::Weights(w) if w.weights.len() == 1 => {
                let (symbol, weight) = w.weights.iter().next()?;
                (*weight == Decimal::ONE && symbol != CASH).then_some(symbol.as_str())
            }
            _ => None,
        }
    }

    /// Trading days of history (beyond today) the tree reads, counting the
    /// days `inverse_vol` and `filter` look back over and what their
    /// components read on each of those days.
    pub fn history_needed(&self) -> usize {
        let operand = |op: &Operand| match op {
            Operand::Indicator {
                indicator, period, ..
            } => indicator.min_bars(*period),
            Operand::Const { .. } => 0,
        };
        match self {
            Node::Weights(_) => 0,
            Node::If(n) => operand(&n.left)
                .max(operand(&n.right))
                .max(n.then.history_needed())
                .max(n.otherwise.history_needed()),
            Node::IfAny(n) => n
                .any
                .iter()
                .map(|c| operand(&c.left).max(operand(&c.right)))
                .max()
                .unwrap_or(0)
                .max(n.then.history_needed())
                .max(n.otherwise.history_needed()),
            Node::Blend(n) => n
                .components
                .iter()
                .map(|c| c.node.history_needed())
                .max()
                .unwrap_or(0),
            Node::InverseVol(n) => {
                n.period
                    + 1
                    + n.components
                        .iter()
                        .map(Node::history_needed)
                        .max()
                        .unwrap_or(0)
            }
            Node::Filter(n) => {
                let own = n.indicator.min_bars(n.period).max(n.period + 1);
                own + n
                    .components
                    .iter()
                    .map(Node::history_needed)
                    .max()
                    .unwrap_or(0)
            }
        }
    }

    /// All symbols referenced by indicator operands (the set of bars the
    /// strategy needs fetched). Leaf-weight symbols are intentionally NOT
    /// included, a symbol the strategy holds but never measures needs no bars,
    /// except under `inverse_vol` and `filter`: those price their components'
    /// holdings to measure their returns.
    pub fn indicator_symbols(&self) -> BTreeSet<String> {
        let mut symbols = BTreeSet::new();
        self.collect_indicator_symbols(&mut symbols);
        symbols
    }

    fn collect_indicator_symbols(&self, out: &mut BTreeSet<String>) {
        let mut add = |operand: &Operand| {
            if let Operand::Indicator { symbol, .. } = operand {
                out.insert(symbol.clone());
            }
        };
        match self {
            Node::Weights(_) => {}
            Node::If(n) => {
                add(&n.left);
                add(&n.right);
                n.then.collect_indicator_symbols(out);
                n.otherwise.collect_indicator_symbols(out);
            }
            Node::IfAny(n) => {
                for c in &n.any {
                    add(&c.left);
                    add(&c.right);
                }
                n.then.collect_indicator_symbols(out);
                n.otherwise.collect_indicator_symbols(out);
            }
            Node::Blend(n) => {
                for c in &n.components {
                    c.node.collect_indicator_symbols(out);
                }
            }
            Node::InverseVol(InverseVolNode { components, .. })
            | Node::Filter(FilterNode { components, .. }) => {
                for c in components {
                    c.collect_indicator_symbols(out);
                    out.extend(c.leaf_symbols().into_iter().filter(|s| s != CASH));
                }
            }
        }
    }

    /// All symbols that can appear in the final allocation (leaf weights).
    pub fn leaf_symbols(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        self.collect_leaf_symbols(&mut out);
        out
    }

    fn collect_leaf_symbols(&self, out: &mut BTreeSet<String>) {
        match self {
            Node::Weights(n) => out.extend(n.weights.keys().cloned()),
            Node::If(n) => {
                n.then.collect_leaf_symbols(out);
                n.otherwise.collect_leaf_symbols(out);
            }
            Node::IfAny(n) => {
                n.then.collect_leaf_symbols(out);
                n.otherwise.collect_leaf_symbols(out);
            }
            Node::Blend(n) => {
                for c in &n.components {
                    c.node.collect_leaf_symbols(out);
                }
            }
            Node::InverseVol(InverseVolNode { components, .. })
            | Node::Filter(FilterNode { components, .. }) => {
                for c in components {
                    c.collect_leaf_symbols(out);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    fn bars_of(closes: &[f64]) -> Vec<AggregateBar> {
        closes
            .iter()
            .enumerate()
            .map(|(i, c)| AggregateBar {
                timestamp: format!("2026-{:02}-{:02}", 1 + i / 28, 28 - (i % 28)),
                close: *c,
                high: *c,
                low: *c,
            })
            .collect()
    }

    fn weights(node: &Node, bars: &BarsBySymbol) -> BTreeMap<String, Decimal> {
        node.evaluate(bars).unwrap().symbols_to_percentages
    }

    fn parse(json: &str) -> Node {
        serde_json::from_str(json).unwrap()
    }

    const GENERIC_TREE: &str = r#"
    {
      "type": "if_any",
      "any": [
        { "left": { "indicator": "rsi", "symbol": "AAA", "period": 2 }, "op": ">", "right": { "const": 90 } },
        { "left": { "indicator": "rsi", "symbol": "BBB", "period": 2 }, "op": ">", "right": { "const": 90 } }
      ],
      "then": { "type": "weights", "weights": { "HEDGE": 1.0 } },
      "else": {
        "type": "if",
        "left": { "indicator": "close", "symbol": "AAA", "period": 0 },
        "op": ">",
        "right": { "indicator": "sma", "symbol": "AAA", "period": 3 },
        "then": { "type": "weights", "weights": { "RISK_ON": 1.0 } },
        "else": { "type": "weights", "weights": { "SAFE": 0.75, "HEDGE": 0.25 } }
      }
    }"#;

    #[test]
    fn parses_and_evaluates_if_any_true_branch() {
        let node = parse(GENERIC_TREE);
        // AAA strictly rising -> RSI 100 > 90 -> HEDGE.
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), bars_of(&[110.0, 100.0, 90.0, 80.0]));
        bars.insert("BBB".into(), bars_of(&[10.0, 20.0, 30.0, 40.0]));
        assert_eq!(
            weights(&node, &bars),
            BTreeMap::from([("HEDGE".to_string(), dec!(1.0))])
        );
    }

    #[test]
    fn if_any_is_true_when_any_single_condition_holds() {
        let node = parse(GENERIC_TREE);
        // AAA falling (RSI 0), BBB rising (RSI 100) -> still HEDGE.
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), bars_of(&[80.0, 90.0, 100.0, 110.0]));
        bars.insert("BBB".into(), bars_of(&[40.0, 30.0, 20.0, 10.0]));
        assert_eq!(
            weights(&node, &bars),
            BTreeMap::from([("HEDGE".to_string(), dec!(1.0))])
        );
    }

    #[test]
    fn falls_through_to_nested_if_then_branch() {
        let node = parse(GENERIC_TREE);
        // Both RSI low; AAA close 100 > SMA3 of (100+90+95)/3 = 95 -> RISK_ON.
        // (Bars are descending: a falling series has the smallest close first.)
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), bars_of(&[100.0, 90.0, 95.0, 105.0]));
        bars.insert("BBB".into(), bars_of(&[10.0, 20.0, 30.0, 40.0]));
        assert_eq!(
            weights(&node, &bars),
            BTreeMap::from([("RISK_ON".to_string(), dec!(1.0))])
        );
    }

    #[test]
    fn falls_through_to_nested_if_else_branch_with_split_leaf() {
        let node = parse(GENERIC_TREE);
        // AAA close 90 < SMA3 of (90+100+95)/3 = 95 -> SAFE 0.75 / HEDGE 0.25.
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), bars_of(&[90.0, 100.0, 95.0, 105.0]));
        bars.insert("BBB".into(), bars_of(&[10.0, 20.0, 30.0, 40.0]));
        assert_eq!(
            weights(&node, &bars),
            BTreeMap::from([
                ("SAFE".to_string(), dec!(0.75)),
                ("HEDGE".to_string(), dec!(0.25))
            ])
        );
    }

    #[test]
    fn blend_applies_weights_and_combines_overlaps() {
        let node = parse(
            r#"{
              "type": "blend",
              "components": [
                { "weight": 0.24, "node": { "type": "weights", "weights": { "AAA": 1.0 } } },
                { "weight": 0.24, "node": { "type": "weights", "weights": { "CCC": 1.0 } } },
                { "weight": 0.52, "node": { "type": "weights", "weights": { "CCC": 1.0 } } }
              ]
            }"#,
        );
        let bars = BarsBySymbol::new();
        let w = weights(&node, &bars);
        assert_eq!(w.get("AAA").copied(), Some(dec!(0.240)));
        assert_eq!(w.get("CCC").copied(), Some(dec!(0.760)));
    }

    #[test]
    fn comparator_less_than_works() {
        let node = parse(
            r#"{
              "type": "if",
              "left": { "indicator": "cumulative_return", "symbol": "AAA", "period": 2 },
              "op": "<",
              "right": { "const": -10 },
              "then": { "type": "weights", "weights": { "SAFE": 1.0 } },
              "else": { "type": "weights", "weights": { "RISK_ON": 1.0 } }
            }"#,
        );
        let mut bars = BarsBySymbol::new();
        // (85 - 100) / 100 * 100 = -15 < -10 -> SAFE
        bars.insert("AAA".into(), bars_of(&[85.0, 90.0, 100.0]));
        assert_eq!(
            weights(&node, &bars),
            BTreeMap::from([("SAFE".to_string(), dec!(1.0))])
        );
    }

    #[test]
    fn missing_symbol_is_an_error() {
        let node = parse(GENERIC_TREE);
        let bars = BarsBySymbol::new();
        assert!(matches!(
            node.evaluate(&bars),
            Err(EvalError::MissingSymbol { symbol }) if symbol == "AAA" || symbol == "BBB"
        ));
    }

    #[test]
    fn insufficient_bars_is_an_error() {
        let node = parse(
            r#"{
              "type": "if",
              "left": { "indicator": "sma", "symbol": "AAA", "period": 200 },
              "op": ">",
              "right": { "const": 0 },
              "then": { "type": "weights", "weights": { "AAA": 1.0 } },
              "else": { "type": "weights", "weights": { "SAFE": 1.0 } }
            }"#,
        );
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), bars_of(&[1.0, 2.0, 3.0]));
        assert!(matches!(
            node.evaluate(&bars),
            Err(EvalError::InsufficientBars { .. })
        ));
    }

    #[test]
    fn unknown_node_type_is_rejected() {
        let result: Result<Node, _> = serde_json::from_str(r#"{ "type": "magic" }"#);
        assert!(result.is_err());
    }

    #[test]
    fn unknown_field_in_node_is_rejected() {
        let result: Result<Node, _> = serde_json::from_str(
            r#"{ "type": "weights", "weights": { "AAA": 1.0 }, "extra": true }"#,
        );
        assert!(result.is_err());
    }

    #[test]
    fn unknown_comparator_is_rejected() {
        let result: Result<Node, _> = serde_json::from_str(
            r#"{
              "type": "if",
              "left": { "const": 1 }, "op": ">=", "right": { "const": 2 },
              "then": { "type": "weights", "weights": { "A": 1.0 } },
              "else": { "type": "weights", "weights": { "B": 1.0 } }
            }"#,
        );
        assert!(result.is_err());
    }

    #[test]
    fn indicator_symbols_are_derived_from_operands_only() {
        let node = parse(GENERIC_TREE);
        let symbols = node.indicator_symbols();
        assert_eq!(
            symbols,
            BTreeSet::from(["AAA".to_string(), "BBB".to_string()])
        );
        // Leaves are separate.
        let leaves = node.leaf_symbols();
        assert!(leaves.contains("HEDGE") && leaves.contains("RISK_ON") && leaves.contains("SAFE"));
    }

    #[test]
    fn trace_records_the_path_actually_walked() {
        let node = parse(GENERIC_TREE);
        // Both RSIs low, so the hedge gate misses and the inner close/SMA gate
        // sends us to RISK_ON.
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), bars_of(&[100.0, 90.0, 95.0, 105.0]));
        bars.insert("BBB".into(), bars_of(&[10.0, 20.0, 30.0, 40.0]));

        let (allocation, trace) = node.evaluate_traced(&bars).unwrap();

        assert_eq!(
            allocation.symbols_to_percentages,
            BTreeMap::from([("RISK_ON".to_string(), dec!(1.0))])
        );
        assert_eq!(trace.steps.len(), 3);
        match &trace.steps[0] {
            TraceStep::Gate {
                conditions,
                any,
                taken,
            } => {
                assert!(any);
                assert!(!taken);
                // Both branches of the `any` are kept, not just the deciding one.
                assert_eq!(conditions.len(), 2);
                assert_eq!(conditions[0].left, "AAA RSI2");
                assert_eq!(conditions[0].op, ">");
                assert_eq!(conditions[0].right, "Fixed Value");
                assert_eq!(conditions[0].right_value, Some(90.0));
                assert!(conditions.iter().all(|c| !c.holds));
            }
            other => panic!("expected the hedge gate first, got {other:?}"),
        }
        match &trace.steps[1] {
            TraceStep::Gate {
                conditions,
                any,
                taken,
            } => {
                assert!(!any);
                assert!(taken);
                assert_eq!(conditions.len(), 1);
                assert_eq!(conditions[0].left, "AAA Close");
                assert_eq!(conditions[0].right, "AAA SMA3");
                assert!(conditions[0].holds);
            }
            other => panic!("expected the close/SMA gate, got {other:?}"),
        }
        assert_eq!(
            trace.steps[2],
            TraceStep::Leaf {
                weights: BTreeMap::from([("RISK_ON".to_string(), dec!(1.0))])
            }
        );
    }

    #[test]
    fn trace_keeps_conditions_that_did_not_decide_the_branch() {
        let node = parse(GENERIC_TREE);
        // AAA falling (RSI 0), BBB rising (RSI 100): the second condition
        // carries the gate, but the first is still worth showing.
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), bars_of(&[80.0, 90.0, 100.0, 110.0]));
        bars.insert("BBB".into(), bars_of(&[40.0, 30.0, 20.0, 10.0]));

        let (_, trace) = node.evaluate_traced(&bars).unwrap();

        match &trace.steps[0] {
            TraceStep::Gate {
                conditions, taken, ..
            } => {
                assert!(taken);
                assert_eq!(conditions.len(), 2);
                assert!(!conditions[0].holds);
                assert!(conditions[1].holds);
            }
            other => panic!("expected a gate, got {other:?}"),
        }
    }

    #[test]
    fn trace_marks_each_blend_component() {
        let node = parse(
            r#"{
              "type": "blend",
              "components": [
                { "weight": 0.6, "node": { "type": "weights", "weights": { "AAA": 1.0 } } },
                { "weight": 0.4, "node": { "type": "weights", "weights": { "CCC": 1.0 } } }
              ]
            }"#,
        );

        let (_, trace) = node.evaluate_traced(&BarsBySymbol::new()).unwrap();

        // Component marker then its leaf, twice over.
        assert_eq!(trace.steps.len(), 4);
        assert_eq!(trace.steps[0], TraceStep::Component { weight: dec!(0.6) });
        assert!(matches!(trace.steps[1], TraceStep::Leaf { .. }));
        assert_eq!(trace.steps[2], TraceStep::Component { weight: dec!(0.4) });
        assert!(matches!(trace.steps[3], TraceStep::Leaf { .. }));
    }

    #[test]
    fn tracing_does_not_change_the_allocation() {
        let node = parse(GENERIC_TREE);
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), bars_of(&[90.0, 100.0, 95.0, 105.0]));
        bars.insert("BBB".into(), bars_of(&[10.0, 20.0, 30.0, 40.0]));

        let plain = node.evaluate(&bars).unwrap();
        let (traced, _) = node.evaluate_traced(&bars).unwrap();

        assert_eq!(plain.symbols_to_percentages, traced.symbols_to_percentages);
    }

    #[test]
    fn trace_flags_an_indicator_that_did_not_compute() {
        // A zero prior close makes cumulative_return divide by zero. The
        // comparison against the resulting infinity is false, so the strategy
        // takes the `else` branch — the trace has to show that this was a
        // failed calculation and not a read on the market.
        let node = parse(
            r#"{
              "type": "if",
              "left": { "indicator": "cumulative_return", "symbol": "AAA", "period": 1 },
              "op": "<",
              "right": { "const": -10 },
              "then": { "type": "weights", "weights": { "SAFE": 1.0 } },
              "else": { "type": "weights", "weights": { "RISK_ON": 1.0 } }
            }"#,
        );
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), bars_of(&[100.0, 0.0]));

        let (allocation, trace) = node.evaluate_traced(&bars).unwrap();

        assert_eq!(
            allocation.symbols_to_percentages,
            BTreeMap::from([("RISK_ON".to_string(), dec!(1.0))])
        );
        match &trace.steps[0] {
            TraceStep::Gate { conditions, .. } => {
                assert_eq!(conditions[0].left_value, None);
                assert!(conditions[0].is_degenerate());
                assert!(!conditions[0].holds);
            }
            other => panic!("expected a gate, got {other:?}"),
        }
    }

    #[test]
    fn an_infinite_indicator_can_take_the_then_branch() {
        // Same broken calculation as above, compared with `>`: +inf beats any
        // constant, so the gate holds. Still flagged as degenerate.
        let node = parse(
            r#"{
              "type": "if",
              "left": { "indicator": "roc", "symbol": "AAA", "period": 1 },
              "op": ">",
              "right": { "const": 5 },
              "then": { "type": "weights", "weights": { "RISK_ON": 1.0 } },
              "else": { "type": "weights", "weights": { "SAFE": 1.0 } }
            }"#,
        );
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), bars_of(&[100.0, 0.0]));

        let (allocation, trace) = node.evaluate_traced(&bars).unwrap();

        assert_eq!(
            allocation.symbols_to_percentages,
            BTreeMap::from([("RISK_ON".to_string(), dec!(1.0))])
        );
        match &trace.steps[0] {
            TraceStep::Gate { conditions, .. } => {
                assert!(conditions[0].is_degenerate());
                assert!(conditions[0].holds);
            }
            other => panic!("expected a gate, got {other:?}"),
        }
    }

    #[test]
    fn degenerate_trace_still_round_trips_through_json() {
        // serde_json writes a bare NaN as `null` and then refuses to read it
        // back as an f64; Option is what makes this survive the store.
        let node = parse(
            r#"{
              "type": "if",
              "left": { "indicator": "cumulative_return", "symbol": "AAA", "period": 1 },
              "op": "<",
              "right": { "const": -10 },
              "then": { "type": "weights", "weights": { "SAFE": 1.0 } },
              "else": { "type": "weights", "weights": { "RISK_ON": 1.0 } }
            }"#,
        );
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), bars_of(&[100.0, 0.0]));
        let (_, trace) = node.evaluate_traced(&bars).unwrap();

        let json = serde_json::to_string(&trace).unwrap();
        let reparsed: Trace = serde_json::from_str(&json).unwrap();

        assert_eq!(trace, reparsed);
    }

    #[test]
    fn trace_round_trips_through_json() {
        let node = parse(GENERIC_TREE);
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), bars_of(&[100.0, 90.0, 95.0, 105.0]));
        bars.insert("BBB".into(), bars_of(&[10.0, 20.0, 30.0, 40.0]));
        let (_, trace) = node.evaluate_traced(&bars).unwrap();

        let json = serde_json::to_string(&trace).unwrap();
        let reparsed: Trace = serde_json::from_str(&json).unwrap();

        assert_eq!(trace, reparsed);
    }

    #[test]
    fn if_any_fails_on_a_later_condition_even_after_one_holds() {
        // AAA rising: its RSI condition already holds, but BBB has no bars.
        let node = parse(GENERIC_TREE);
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), bars_of(&[110.0, 100.0, 90.0, 80.0]));
        assert_eq!(
            node.evaluate(&bars).unwrap_err(),
            EvalError::MissingSymbol {
                symbol: "BBB".to_string()
            }
        );
    }

    #[test]
    fn weights_are_returned_as_written_even_if_they_do_not_sum_to_one() {
        let node = parse(r#"{ "type": "weights", "weights": { "AAA": 0.9, "BBB": 0.6 } }"#);
        assert_eq!(
            weights(&node, &BarsBySymbol::new()),
            BTreeMap::from([
                ("AAA".to_string(), dec!(0.9)),
                ("BBB".to_string(), dec!(0.6))
            ])
        );
    }

    /// Descending daily bars (index 0 newest) with valid dates for up to 336 bars.
    fn series(closes: &[f64]) -> Vec<AggregateBar> {
        closes
            .iter()
            .enumerate()
            .map(|(i, c)| AggregateBar {
                timestamp: format!("2026-{:02}-{:02}", 12 - i / 28, 28 - (i % 28)),
                close: *c,
                high: *c,
                low: *c,
            })
            .collect()
    }

    /// Closes (newest first) whose daily returns alternate +r and -r.
    fn zigzag(r: f64, n: usize) -> Vec<f64> {
        let mut chronological = vec![100.0];
        for i in 1..n {
            let step = if i % 2 == 0 { 1.0 + r } else { 1.0 - r };
            chronological.push(chronological[i - 1] * step);
        }
        chronological.reverse();
        chronological
    }

    fn as_f64(w: &BTreeMap<String, Decimal>) -> BTreeMap<String, f64> {
        use rust_decimal::prelude::ToPrimitive;
        w.iter()
            .map(|(k, v)| (k.clone(), v.to_f64().unwrap()))
            .collect()
    }

    #[test]
    fn inverse_vol_gives_the_calmer_fund_more() {
        // Returns alternate ±1% and ±2%: volatilities 1% and 2%, so 2/3 and 1/3.
        let node = parse(
            r#"{ "type": "inverse_vol", "period": 4, "components": [
                  { "type": "weights", "weights": { "CALM": 1.0 } },
                  { "type": "weights", "weights": { "WILD": 1.0 } } ] }"#,
        );
        let mut bars = BarsBySymbol::new();
        bars.insert("CALM".into(), series(&zigzag(0.01, 10)));
        bars.insert("WILD".into(), series(&zigzag(0.02, 10)));
        let w = as_f64(&weights(&node, &bars));
        assert!((w["CALM"] - 2.0 / 3.0).abs() < 1e-9, "{w:?}");
        assert!((w["WILD"] - 1.0 / 3.0).abs() < 1e-9, "{w:?}");
    }

    #[test]
    fn inverse_vol_splits_equally_when_no_volatility_can_be_measured() {
        let node = parse(
            r#"{ "type": "inverse_vol", "period": 3, "components": [
                  { "type": "weights", "weights": { "AAA": 1.0 } },
                  { "type": "weights", "weights": { "BBB": 1.0 } } ] }"#,
        );
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), series(&[100.0; 6]));
        bars.insert("BBB".into(), series(&[50.0; 6]));
        let w = as_f64(&weights(&node, &bars));
        assert!((w["AAA"] - 0.5).abs() < 1e-12 && (w["BBB"] - 0.5).abs() < 1e-12);
    }

    /// SWITCH holds RISE when SIG closes above 50 and FALL otherwise; FLAT
    /// barely moves. A filter ranks them on the returns they actually earned.
    const SWITCH_FILTER: &str = r#"{
      "type": "filter", "select": "top", "count": 1,
      "indicator": "moving_average_return", "period": 3,
      "components": [
        { "type": "if",
          "left": { "indicator": "close", "symbol": "SIG", "period": 0 },
          "op": ">", "right": { "const": 50 },
          "then": { "type": "weights", "weights": { "RISE": 1.0 } },
          "else": { "type": "weights", "weights": { "FALL": 1.0 } } },
        { "type": "weights", "weights": { "FLAT": 1.0 } }
      ] }"#;

    fn switch_bars(sig: &[f64]) -> BarsBySymbol {
        let mut bars = BarsBySymbol::new();
        bars.insert("SIG".into(), series(sig));
        bars.insert(
            "RISE".into(),
            series(&[130.0, 120.0, 110.0, 100.0, 90.0, 80.0]),
        );
        bars.insert(
            "FALL".into(),
            series(&[70.0, 80.0, 90.0, 100.0, 110.0, 120.0]),
        );
        bars.insert(
            "FLAT".into(),
            series(&[100.3, 100.2, 100.1, 100.0, 99.9, 99.8]),
        );
        bars
    }

    #[test]
    fn filter_ranks_a_sub_strategy_on_what_it_held_each_day() {
        // SIG was above 50 every day: the switch held RISE and wins.
        let bars = switch_bars(&[60.0, 60.0, 60.0, 60.0, 60.0, 60.0]);
        let node = parse(SWITCH_FILTER);
        assert_eq!(
            weights(&node, &bars),
            BTreeMap::from([("RISE".to_string(), dec!(1))])
        );
    }

    #[test]
    fn filter_does_not_credit_a_sub_strategy_with_todays_choice() {
        // SIG crosses 50 only today. Today the switch would hold RISE, but on
        // the days being ranked it held FALL and lost, so FLAT wins.
        let bars = switch_bars(&[60.0, 40.0, 40.0, 40.0, 40.0, 40.0]);
        let node = parse(SWITCH_FILTER);
        assert_eq!(
            weights(&node, &bars),
            BTreeMap::from([("FLAT".to_string(), dec!(1))])
        );
    }

    #[test]
    fn filter_ranks_single_funds_on_their_own_bars() {
        // Lowest 2-day RSI: DOWN fell, the others rose.
        let node = parse(
            r#"{ "type": "filter", "select": "bottom", "count": 1, "indicator": "rsi", "period": 2,
                 "components": [
                   { "type": "weights", "weights": { "UP": 1.0 } },
                   { "type": "weights", "weights": { "DOWN": 1.0 } },
                   { "type": "weights", "weights": { "ALSO_UP": 1.0 } } ] }"#,
        );
        let mut bars = BarsBySymbol::new();
        bars.insert("UP".into(), series(&[104.0, 103.0, 102.0, 101.0]));
        bars.insert("DOWN".into(), series(&[96.0, 97.0, 98.0, 99.0]));
        bars.insert("ALSO_UP".into(), series(&[110.0, 105.0, 100.0, 95.0]));
        assert_eq!(
            weights(&node, &bars),
            BTreeMap::from([("DOWN".to_string(), dec!(1))])
        );
    }

    #[test]
    fn filter_holds_its_picks_in_equal_parts() {
        let node = parse(
            r#"{ "type": "filter", "select": "top", "count": 2, "indicator": "cumulative_return", "period": 2,
                 "components": [
                   { "type": "weights", "weights": { "A": 1.0 } },
                   { "type": "weights", "weights": { "B": 1.0 } },
                   { "type": "weights", "weights": { "C": 1.0 } } ] }"#,
        );
        let mut bars = BarsBySymbol::new();
        bars.insert("A".into(), series(&[120.0, 110.0, 100.0]));
        bars.insert("B".into(), series(&[90.0, 95.0, 100.0]));
        bars.insert("C".into(), series(&[105.0, 102.0, 100.0]));
        let w = as_f64(&weights(&node, &bars));
        assert_eq!(w.len(), 2, "{w:?}");
        assert!(
            (w["A"] - 0.5).abs() < 1e-12 && (w["C"] - 0.5).abs() < 1e-12,
            "{w:?}"
        );
    }

    #[test]
    fn moving_average_return_works_as_an_if_operand() {
        let node = parse(
            r#"{ "type": "if",
                 "left": { "indicator": "moving_average_return", "symbol": "AAA", "period": 2 },
                 "op": ">",
                 "right": { "indicator": "moving_average_return", "symbol": "BBB", "period": 2 },
                 "then": { "type": "weights", "weights": { "AAA": 1.0 } },
                 "else": { "type": "weights", "weights": { "BBB": 1.0 } } }"#,
        );
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), series(&[121.0, 110.0, 100.0]));
        bars.insert("BBB".into(), series(&[100.0, 100.0, 100.0]));
        assert_eq!(
            weights(&node, &bars),
            BTreeMap::from([("AAA".to_string(), dec!(1.0))])
        );
    }

    #[test]
    fn inverse_vol_and_filter_fetch_the_funds_they_price() {
        let node = parse(SWITCH_FILTER);
        let symbols = node.indicator_symbols();
        for s in ["SIG", "RISE", "FALL", "FLAT"] {
            assert!(symbols.contains(s), "{s} missing from {symbols:?}");
        }
        // Outside these nodes leaves are still not fetched for indicators.
        assert!(!parse(GENERIC_TREE).indicator_symbols().contains("HEDGE"));
    }

    #[test]
    fn history_needed_stacks_through_nesting() {
        let node = parse(
            r#"{ "type": "inverse_vol", "period": 20, "components": [
                  { "type": "filter", "select": "top", "count": 1,
                    "indicator": "moving_average_return", "period": 10,
                    "components": [
                      { "type": "if",
                        "left": { "indicator": "sma", "symbol": "AAA", "period": 50 },
                        "op": ">", "right": { "const": 0 },
                        "then": { "type": "weights", "weights": { "AAA": 1.0 } },
                        "else": { "type": "weights", "weights": { "CCC": 1.0 } } },
                      { "type": "weights", "weights": { "CCC": 1.0 } } ] } ] }"#,
        );
        assert_eq!(node.history_needed(), 21 + 11 + 50);
    }

    #[test]
    fn trace_marks_each_weighted_component_of_inverse_vol() {
        let node = parse(
            r#"{ "type": "inverse_vol", "period": 4, "components": [
                  { "type": "weights", "weights": { "CALM": 1.0 } },
                  { "type": "weights", "weights": { "WILD": 1.0 } } ] }"#,
        );
        let mut bars = BarsBySymbol::new();
        bars.insert("CALM".into(), series(&zigzag(0.01, 10)));
        bars.insert("WILD".into(), series(&zigzag(0.02, 10)));
        let (_, trace) = node.evaluate_traced(&bars).unwrap();
        assert_eq!(trace.steps.len(), 4);
        assert!(matches!(trace.steps[0], TraceStep::Component { .. }));
        assert!(matches!(trace.steps[1], TraceStep::Leaf { .. }));
    }

    fn two_funds_filter(select: &str) -> Node {
        parse(&format!(
            r#"{{ "type": "filter", "select": "{select}", "count": 1, "indicator": "cumulative_return", "period": 2,
                 "components": [
                   {{ "type": "weights", "weights": {{ "AAA": 1.0 }} }},
                   {{ "type": "weights", "weights": {{ "BBB": 1.0 }} }} ] }}"#
        ))
    }

    #[test]
    fn filter_breaks_ties_toward_the_later_component_for_top_and_the_earlier_for_bottom() {
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), series(&[110.0, 105.0, 100.0]));
        bars.insert("BBB".into(), series(&[110.0, 105.0, 100.0]));
        assert_eq!(
            weights(&two_funds_filter("top"), &bars),
            BTreeMap::from([("BBB".to_string(), dec!(1))])
        );
        assert_eq!(
            weights(&two_funds_filter("bottom"), &bars),
            BTreeMap::from([("AAA".to_string(), dec!(1))])
        );
    }

    #[test]
    fn filter_leaves_out_a_component_it_cannot_score() {
        // BBB rose far more but has too little history for a 2-day return.
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), series(&[101.0, 100.5, 100.0]));
        bars.insert("BBB".into(), series(&[200.0, 100.0]));
        assert_eq!(
            weights(&two_funds_filter("top"), &bars),
            BTreeMap::from([("AAA".to_string(), dec!(1))])
        );
    }

    #[test]
    fn filter_holds_nothing_when_no_component_can_be_scored() {
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), series(&[101.0, 100.0]));
        bars.insert("BBB".into(), series(&[200.0, 100.0]));
        assert!(weights(&two_funds_filter("top"), &bars).is_empty());
    }

    #[test]
    fn filter_cannot_rank_a_sub_strategy_by_a_price_indicator() {
        let node = parse(
            r#"{ "type": "filter", "select": "top", "count": 1, "indicator": "rsi", "period": 2,
                 "components": [
                   { "type": "weights", "weights": { "AAA": 0.5, "BBB": 0.5 } },
                   { "type": "weights", "weights": { "AAA": 1.0 } } ] }"#,
        );
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), series(&[103.0, 102.0, 101.0, 100.0]));
        bars.insert("BBB".into(), series(&[97.0, 98.0, 99.0, 100.0]));
        assert!(matches!(
            node.evaluate(&bars),
            Err(EvalError::Unsupported(_))
        ));
    }

    #[test]
    fn inverse_vol_keeps_a_fund_that_missed_a_bar() {
        // HOLE has no bar on one day in the window. Its last close carries
        // over, so it stays in with a real volatility instead of dropping out.
        let mut hole = series(&zigzag(0.02, 10));
        hole.remove(3);
        let node = parse(
            r#"{ "type": "inverse_vol", "period": 4, "components": [
                  { "type": "weights", "weights": { "CALM": 1.0 } },
                  { "type": "weights", "weights": { "HOLE": 1.0 } } ] }"#,
        );
        let mut bars = BarsBySymbol::new();
        bars.insert("CALM".into(), series(&zigzag(0.01, 10)));
        bars.insert("HOLE".into(), hole);
        let w = as_f64(&weights(&node, &bars));
        assert!(w["HOLE"] > 0.05 && w["HOLE"] < w["CALM"], "{w:?}");
    }

    #[test]
    fn a_nested_filter_that_picked_nothing_counts_as_unknown_not_flat() {
        // The inner filter's funds have 2 bars, too few for a 3-day return on
        // any day, so it picks nothing and its history is unknown. Counted as
        // a flat 0%, it would outrank LOSER (which fell) and leave the outer
        // filter holding nothing; counted as unknown, it's left out.
        let node = parse(
            r#"{ "type": "filter", "select": "top", "count": 1, "indicator": "cumulative_return", "period": 3,
                 "components": [
                   { "type": "filter", "select": "top", "count": 1, "indicator": "cumulative_return", "period": 3,
                     "components": [
                       { "type": "weights", "weights": { "NEW1": 1.0 } },
                       { "type": "weights", "weights": { "NEW2": 1.0 } } ] },
                   { "type": "weights", "weights": { "LOSER": 1.0 } } ] }"#,
        );
        let mut bars = BarsBySymbol::new();
        bars.insert("NEW1".into(), series(&[11.0, 10.0]));
        bars.insert("NEW2".into(), series(&[21.0, 20.0]));
        bars.insert("LOSER".into(), series(&[90.0, 94.0, 97.0, 100.0, 102.0]));
        assert_eq!(
            weights(&node, &bars),
            BTreeMap::from([("LOSER".to_string(), dec!(1))])
        );
    }

    #[test]
    fn existing_nodes_evaluate_the_same_next_to_new_ones() {
        // GENERIC_TREE alone, then blended half and half with a filter over
        // other funds: its half must be exactly half of what it gives alone.
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), series(&[100.0, 90.0, 95.0, 105.0]));
        bars.insert("BBB".into(), series(&[10.0, 20.0, 30.0, 40.0]));
        bars.insert("CALM".into(), series(&zigzag(0.01, 10)));
        bars.insert("WILD".into(), series(&zigzag(0.02, 10)));
        let alone = weights(&parse(GENERIC_TREE), &bars);
        let blended = parse(&format!(
            r#"{{ "type": "blend", "components": [
                 {{ "weight": 0.5, "node": {GENERIC_TREE} }},
                 {{ "weight": 0.5, "node": {{ "type": "inverse_vol", "period": 4, "components": [
                     {{ "type": "weights", "weights": {{ "CALM": 1.0 }} }},
                     {{ "type": "weights", "weights": {{ "WILD": 1.0 }} }} ] }} }} ] }}"#
        ));
        let mixed = weights(&blended, &bars);
        for (symbol, weight) in &alone {
            assert_eq!(mixed[symbol], weight * dec!(0.5), "{symbol}");
        }
        assert!(mixed.contains_key("CALM") && mixed.contains_key("WILD"));
    }

    #[test]
    fn new_node_types_round_trip_through_json() {
        let node = parse(SWITCH_FILTER);
        let reparsed: Node = serde_json::from_str(&serde_json::to_string(&node).unwrap()).unwrap();
        let bars = switch_bars(&[60.0, 40.0, 40.0, 40.0, 40.0, 40.0]);
        assert_eq!(weights(&node, &bars), weights(&reparsed, &bars));
    }

    #[test]
    fn const_operand_round_trips() {
        let node = parse(GENERIC_TREE);
        let json = serde_json::to_string(&node).unwrap();
        let reparsed: Node = serde_json::from_str(&json).unwrap();
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), bars_of(&[110.0, 100.0, 90.0, 80.0]));
        bars.insert("BBB".into(), bars_of(&[10.0, 20.0, 30.0, 40.0]));
        assert_eq!(weights(&node, &bars), weights(&reparsed, &bars));
    }
}
