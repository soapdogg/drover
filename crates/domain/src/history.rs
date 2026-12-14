//! Earlier days, for the nodes that weigh components by how they've behaved.
//!
//! `inverse_vol` and `filter` rank or weight their components on recent daily
//! returns. For a single fund that is its price history. For anything else (an
//! `if`, a `blend`, another `inverse_vol`) it is what the component would have
//! earned holding, each day, what it would have chosen at the close before. So
//! this evaluates sub-trees as of earlier days and prices those allocations.
//!
//! As of a day, each fund's history is its bars up to and including that day,
//! the same view a backtest gives the whole tree on that day. On an earlier day,
//! an indicator without enough history is NaN (its comparison is false) rather
//! than an error; today's evaluation still errors on it, as it always has.
//!
//! Day `d` counts back from the newest bar date across all funds (`d = 0`).
//! A fund with no bar on one of those days (a thin trading day, a data gap)
//! keeps its last close, so it earns 0% that day rather than breaking the
//! window; only days before its first bar have no return (NaN).
//!
//! A `filter` that can't score any component on an earlier day holds
//! [`UNKNOWN`] that day, a placeholder whose return is NaN. So "couldn't tell"
//! stays unknown through blends and nesting instead of reading as a flat 0%.
//! Results are memoised by node and day for the life of one evaluation, so a
//! sub-tree read by several look-backs is evaluated once per day.

use crate::model::{BarsBySymbol, CASH};
use crate::tree::{EvalError, FilterNode, IndicatorKind, InverseVolNode, Node, Operand, Select};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// Placeholder holding for a `filter` that picked nothing on an earlier day.
/// Not a valid ticker, so it can't collide with a real one.
const UNKNOWN: &str = "\u{0}unknown";

/// An allocation as (symbol id, weight) pairs.
type Alloc = Rc<Vec<(u32, f64)>>;

pub(crate) struct History<'a> {
    bars: &'a BarsBySymbol,
    /// Every bar date across all funds, newest first. Built on first use.
    days: Option<Vec<&'a str>>,
    names: Vec<String>,
    ids: HashMap<String, u32>,
    allocs: HashMap<(usize, usize), Alloc>,
    returns: HashMap<(usize, usize), f64>,
    fund_returns: HashMap<(u32, usize), f64>,
    values: HashMap<(u32, IndicatorKind, usize, usize), f64>,
}

fn key(node: &Node) -> usize {
    node as *const Node as usize
}

impl<'a> History<'a> {
    pub(crate) fn new(bars: &'a BarsBySymbol) -> Self {
        Self {
            bars,
            days: None,
            names: Vec::new(),
            ids: HashMap::new(),
            allocs: HashMap::new(),
            returns: HashMap::new(),
            fund_returns: HashMap::new(),
            values: HashMap::new(),
        }
    }

    /// Each component's weight as of day `d`, in component order.
    pub(crate) fn inverse_vol_weights(
        &mut self,
        node: &InverseVolNode,
        d: usize,
    ) -> Result<Vec<f64>, EvalError> {
        let mut inverse = Vec::with_capacity(node.components.len());
        for component in &node.components {
            let returns = self.component_returns(component, d, node.period)?;
            let sd = population_sd(&returns);
            inverse.push(if sd > 0.0 && sd.is_finite() {
                1.0 / sd
            } else {
                0.0
            });
        }
        let total: f64 = inverse.iter().sum();
        Ok(if total > 0.0 {
            inverse.iter().map(|x| x / total).collect()
        } else {
            vec![1.0 / node.components.len() as f64; node.components.len()]
        })
    }

    /// Indices of the components a filter holds as of day `d`, best first.
    pub(crate) fn filter_picks(
        &mut self,
        node: &FilterNode,
        d: usize,
    ) -> Result<Vec<usize>, EvalError> {
        let mut scored = Vec::with_capacity(node.components.len());
        for (i, component) in node.components.iter().enumerate() {
            let value = self.score(node, component, d)?;
            if !value.is_nan() {
                scored.push((value, i));
            }
        }
        match node.select {
            Select::Top => scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1))),
            Select::Bottom => scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))),
        }
        Ok(scored
            .into_iter()
            .take(node.count)
            .map(|(_, i)| i)
            .collect())
    }

    fn score(&mut self, node: &FilterNode, component: &Node, d: usize) -> Result<f64, EvalError> {
        if let Some(fund) = component.single_fund() {
            return self.indicator(node.indicator, fund, node.period, d);
        }
        let returns = self.component_returns(component, d, node.period)?;
        if returns.iter().any(|r| r.is_nan()) {
            return Ok(f64::NAN);
        }
        match node.indicator {
            IndicatorKind::MovingAverageReturn => {
                Ok(returns.iter().sum::<f64>() / returns.len() as f64 * 100.0)
            }
            IndicatorKind::CumulativeReturn => {
                Ok((returns.iter().map(|r| 1.0 + r).product::<f64>() - 1.0) * 100.0)
            }
            other => Err(EvalError::Unsupported(format!(
                "filter can rank a sub-strategy only by moving_average_return or \
                 cumulative_return, not {other:?}"
            ))),
        }
    }

    /// The component's daily returns on days `d .. d + period`, newest first.
    fn component_returns(
        &mut self,
        node: &Node,
        d: usize,
        period: usize,
    ) -> Result<Vec<f64>, EvalError> {
        (d..d + period)
            .map(|day| self.node_return(node, day))
            .collect()
    }

    /// What `node` earned over the session ending on day `d`: what it held as
    /// of the close of day `d + 1`, priced over the next day.
    fn node_return(&mut self, node: &Node, d: usize) -> Result<f64, EvalError> {
        if let Some(fund) = node.single_fund() {
            let id = self.id(fund);
            return Ok(self.fund_return(id, d));
        }
        if let Some(r) = self.returns.get(&(key(node), d)) {
            return Ok(*r);
        }
        let held = self.alloc(node, d + 1)?;
        let mut total = 0.0;
        for &(id, weight) in held.iter() {
            total += weight * self.fund_return(id, d);
        }
        self.returns.insert((key(node), d), total);
        Ok(total)
    }

    /// What `node` holds as of the close of day `d`.
    fn alloc(&mut self, node: &Node, d: usize) -> Result<Alloc, EvalError> {
        if let Some(a) = self.allocs.get(&(key(node), d)) {
            return Ok(a.clone());
        }
        let a: Alloc = match node {
            Node::Weights(w) => {
                let pairs = w
                    .weights
                    .iter()
                    .map(|(s, x)| {
                        use rust_decimal::prelude::ToPrimitive;
                        (self.id(s), x.to_f64().unwrap_or(0.0))
                    })
                    .collect();
                Rc::new(pairs)
            }
            Node::If(n) => {
                let left = self.operand(&n.left, d)?;
                let right = self.operand(&n.right, d)?;
                if n.op.compare(left, right) {
                    self.alloc(&n.then, d)?
                } else {
                    self.alloc(&n.otherwise, d)?
                }
            }
            Node::IfAny(n) => {
                let mut taken = false;
                for c in &n.any {
                    let left = self.operand(&c.left, d)?;
                    let right = self.operand(&c.right, d)?;
                    taken |= c.op.compare(left, right);
                }
                if taken {
                    self.alloc(&n.then, d)?
                } else {
                    self.alloc(&n.otherwise, d)?
                }
            }
            Node::Blend(n) => {
                use rust_decimal::prelude::ToPrimitive;
                let mut parts = Vec::with_capacity(n.components.len());
                for c in &n.components {
                    parts.push((self.alloc(&c.node, d)?, c.weight.to_f64().unwrap_or(0.0)));
                }
                self.mix(&parts)
            }
            Node::InverseVol(n) => {
                let weights = self.inverse_vol_weights(n, d)?;
                let mut parts = Vec::with_capacity(n.components.len());
                for (c, w) in n.components.iter().zip(weights) {
                    if w > 0.0 {
                        parts.push((self.alloc(c, d)?, w));
                    }
                }
                self.mix(&parts)
            }
            Node::Filter(n) => {
                let picked = self.filter_picks(n, d)?;
                if picked.is_empty() {
                    let unknown = self.id(UNKNOWN);
                    let a: Alloc = Rc::new(vec![(unknown, 1.0)]);
                    self.allocs.insert((key(node), d), a.clone());
                    return Ok(a);
                }
                let w = 1.0 / picked.len() as f64;
                let mut parts = Vec::with_capacity(picked.len());
                for i in picked {
                    parts.push((self.alloc(&n.components[i], d)?, w));
                }
                self.mix(&parts)
            }
        };
        self.allocs.insert((key(node), d), a.clone());
        Ok(a)
    }

    fn mix(&self, parts: &[(Alloc, f64)]) -> Alloc {
        let mut total = vec![0.0; self.names.len()];
        let mut seen = vec![false; self.names.len()];
        let mut order = Vec::new();
        for (alloc, w) in parts {
            for &(id, x) in alloc.iter() {
                let i = id as usize;
                if !seen[i] {
                    seen[i] = true;
                    order.push(id);
                }
                total[i] += x * w;
            }
        }
        Rc::new(
            order
                .into_iter()
                .map(|id| (id, total[id as usize]))
                .collect(),
        )
    }

    fn operand(&mut self, op: &Operand, d: usize) -> Result<f64, EvalError> {
        match op {
            Operand::Const { value } => Ok(*value),
            Operand::Indicator {
                indicator,
                symbol,
                period,
            } => self.indicator(*indicator, symbol, *period, d),
        }
    }

    /// `kind` on `fund` as of day `d`, computed exactly as today's evaluation
    /// would on bars cut off at that day. NaN when there isn't enough history.
    fn indicator(
        &mut self,
        kind: IndicatorKind,
        fund: &str,
        period: usize,
        d: usize,
    ) -> Result<f64, EvalError> {
        let id = self.id(fund);
        if let Some(v) = self.values.get(&(id, kind, period, d)) {
            return Ok(*v);
        }
        let series = self
            .bars
            .get(fund)
            .ok_or_else(|| EvalError::MissingSymbol {
                symbol: fund.to_string(),
            })?;
        let value = match self.day(d) {
            None => f64::NAN,
            Some(day) => {
                let start = series.partition_point(|b| b.timestamp.as_str() > day);
                let view = &series[start..];
                if view.len() < kind.min_bars(period) {
                    f64::NAN
                } else {
                    kind.compute(view, period)
                }
            }
        };
        self.values.insert((id, kind, period, d), value);
        Ok(value)
    }

    /// Close-to-close return of a fund over the session ending on day `d`.
    /// NaN when it has no bar on either day; zero for cash.
    fn fund_return(&mut self, id: u32, d: usize) -> f64 {
        if let Some(r) = self.fund_returns.get(&(id, d)) {
            return *r;
        }
        let name = self.names[id as usize].as_str();
        let series = self.bars.get(name);
        let r = if name == CASH {
            0.0
        } else if name == UNKNOWN {
            f64::NAN
        } else {
            match (self.day(d), self.day(d + 1), series) {
                (Some(today), Some(before), Some(series)) => {
                    match (close_as_of(series, today), close_as_of(series, before)) {
                        (Some(now), Some(then)) => now / then - 1.0,
                        _ => f64::NAN,
                    }
                }
                _ => f64::NAN,
            }
        };
        self.fund_returns.insert((id, d), r);
        r
    }

    fn day(&mut self, d: usize) -> Option<&'a str> {
        let bars = self.bars;
        let days = self.days.get_or_insert_with(|| {
            let unique: HashSet<&'a str> = bars
                .values()
                .flat_map(|series| series.iter().map(|b| b.timestamp.as_str()))
                .collect();
            let mut days: Vec<&'a str> = unique.into_iter().collect();
            days.sort_unstable_by(|a, b| b.cmp(a));
            days
        });
        days.get(d).copied()
    }

    fn id(&mut self, symbol: &str) -> u32 {
        if let Some(id) = self.ids.get(symbol) {
            return *id;
        }
        let id = self.names.len() as u32;
        self.names.push(symbol.to_string());
        self.ids.insert(symbol.to_string(), id);
        id
    }
}

/// The fund's close as of `day`: its bar that day, or its last bar before it
/// (no trade, no change). `None` before its first bar. Bars run newest first.
fn close_as_of(series: &[crate::model::AggregateBar], day: &str) -> Option<f64> {
    let i = series.partition_point(|b| b.timestamp.as_str() > day);
    series.get(i).map(|b| b.close)
}

fn population_sd(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::AggregateBar;
    use rust_decimal::prelude::ToPrimitive;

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

    /// A deterministic wiggle, so indicators cross their thresholds now and then.
    fn wiggle(seed: f64, n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                100.0 + 10.0 * ((i as f64 * 0.7 + seed).sin() + 0.5 * (i as f64 * 1.9 + seed).cos())
            })
            .collect()
    }

    /// Evaluating a sub-tree as of an earlier day must give what evaluating
    /// the whole tree on bars cut off at that day gives, for every node type
    /// the evaluator already had.
    #[test]
    fn earlier_days_match_evaluating_on_cut_off_bars() {
        let node: Node = serde_json::from_str(
            r#"{
              "type": "if_any",
              "any": [
                { "left": { "indicator": "rsi", "symbol": "AAA", "period": 3 }, "op": ">", "right": { "const": 70 } },
                { "left": { "indicator": "roc", "symbol": "BBB", "period": 2 }, "op": "<", "right": { "const": -8 } }
              ],
              "then": { "type": "weights", "weights": { "HEDGE": 1.0 } },
              "else": {
                "type": "blend",
                "components": [
                  { "weight": 0.6, "node": {
                    "type": "if",
                    "left": { "indicator": "close", "symbol": "AAA", "period": 0 },
                    "op": ">",
                    "right": { "indicator": "sma", "symbol": "AAA", "period": 5 },
                    "then": { "type": "weights", "weights": { "AAA": 1.0 } },
                    "else": { "type": "weights", "weights": { "SAFE": 0.75, "BBB": 0.25 } } } },
                  { "weight": 0.4, "node": {
                    "type": "if",
                    "left": { "indicator": "moving_average_return", "symbol": "BBB", "period": 3 },
                    "op": ">",
                    "right": { "indicator": "cumulative_return", "symbol": "AAA", "period": 4 },
                    "then": { "type": "weights", "weights": { "BBB": 1.0 } },
                    "else": { "type": "weights", "weights": { "SAFE": 1.0 } } } }
                ]
              }
            }"#,
        )
        .unwrap();
        let mut bars = BarsBySymbol::new();
        bars.insert("AAA".into(), series(&wiggle(0.0, 60)));
        bars.insert("BBB".into(), series(&wiggle(2.0, 60)));
        let mut history = History::new(&bars);
        let mut distinct = std::collections::BTreeSet::new();
        for d in 0..40 {
            let cut: BarsBySymbol = bars
                .iter()
                .map(|(k, v)| (k.clone(), v[d..].to_vec()))
                .collect();
            let expected = node.evaluate(&cut).unwrap().symbols_to_percentages;
            let got = history.alloc(&node, d).unwrap();
            let got: std::collections::BTreeMap<String, f64> = got
                .iter()
                .map(|(id, w)| (history.names[*id as usize].clone(), *w))
                .collect();
            assert_eq!(
                got.len(),
                expected.len(),
                "day {d}: {got:?} vs {expected:?}"
            );
            for (symbol, weight) in &expected {
                assert!(
                    (got[symbol] - weight.to_f64().unwrap()).abs() < 1e-12,
                    "day {d}: {got:?} vs {expected:?}"
                );
            }
            distinct.insert(format!("{expected:?}"));
        }
        // The test means something only if the branches actually change.
        assert!(
            distinct.len() >= 3,
            "only {} distinct allocations",
            distinct.len()
        );
    }

    #[test]
    fn a_fund_missing_a_bar_keeps_its_last_close() {
        // GAP has no bar on the middle day: 0% that day, and the next day's
        // return spans the gap. Before its first bar it still has none.
        let bar = |day: &str, close: f64| AggregateBar {
            timestamp: day.to_string(),
            close,
            high: close,
            low: close,
        };
        let mut bars = BarsBySymbol::new();
        bars.insert(
            "FULL".into(),
            vec![
                bar("2026-12-04", 4.0),
                bar("2026-12-03", 3.0),
                bar("2026-12-02", 2.0),
                bar("2026-12-01", 1.0),
            ],
        );
        bars.insert(
            "GAP".into(),
            vec![
                bar("2026-12-04", 121.0),
                bar("2026-12-02", 110.0),
                bar("2026-12-01", 100.0),
            ],
        );
        let mut history = History::new(&bars);
        let gap = history.id("GAP");
        assert!((history.fund_return(gap, 0) - 0.1).abs() < 1e-12);
        assert_eq!(history.fund_return(gap, 1), 0.0);
        assert!((history.fund_return(gap, 2) - 0.1).abs() < 1e-12);
        assert!(history.fund_return(gap, 3).is_nan());
    }

    #[test]
    fn a_fund_without_a_bar_that_day_has_no_return() {
        let mut bars = BarsBySymbol::new();
        bars.insert("OLD".into(), series(&[103.0, 102.0, 101.0, 100.0]));
        bars.insert("NEW".into(), series(&[11.0, 10.0]));
        let mut history = History::new(&bars);
        let new = history.id("NEW");
        assert!((history.fund_return(new, 0) - 0.1).abs() < 1e-12);
        assert!(history.fund_return(new, 1).is_nan());
        let cash = history.id(CASH);
        assert_eq!(history.fund_return(cash, 2), 0.0);
    }
}
