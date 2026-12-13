//! The plain data types the rest of Drover passes around.

use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Pseudo-symbol representing uninvested cash in allocation maps.
pub const CASH: &str = "CASH";

/// One price bar. Daily bars are kept newest first (index 0 is the most
/// recent trading day); intraday bars oldest first. See [`BarsBySymbol`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AggregateBar {
    pub timestamp: String,
    pub close: f64,
    pub high: f64,
    pub low: f64,
}

/// Price bars keyed by symbol. Daily bars are newest first, intraday bars
/// oldest first; each [`crate::broker::Broker`] method states its order.
pub type BarsBySymbol = HashMap<String, Vec<AggregateBar>>;

/// The account's balances as the broker reports them, in dollars.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Account {
    pub equity: f64,
    pub buying_power: f64,
    pub cash: f64,
}

/// One open position: how many shares of a symbol are held, and at what price.
#[derive(Debug, Clone, PartialEq)]
pub struct Position {
    pub symbol: String,
    pub quantity: f64,
    pub current_price: f64,
    /// The prior session's closing price, when the broker reports one. The
    /// day's move on the position is `quantity * (current_price - lastday_price)`.
    /// Reporting only; the rebalancer never reads it.
    pub lastday_price: Option<f64>,
}

/// A single executed trade fill, used to reconstruct tax lots. `side` is
/// "buy" or "sell"; `traded_on` is the date portion (YYYY-MM-DD) of the fill.
#[derive(Debug, Clone, PartialEq)]
pub struct Fill {
    pub symbol: String,
    pub side: String,
    pub quantity: f64,
    pub price: f64,
    pub traded_on: String,
}

/// Money moved into or out of the account from outside: a deposit is positive,
/// a withdrawal negative. `created_at` is the broker's RFC 3339 timestamp for
/// when it was booked.
#[derive(Debug, Clone, PartialEq)]
pub struct CashFlow {
    pub created_at: String,
    pub amount: f64,
}

/// Strategy output: symbol -> weight in [0, 1].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetAllocation {
    pub symbols_to_percentages: BTreeMap<String, Decimal>,
}

/// A dollar allocation with its share of account equity (0..100).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortfolioAllocation {
    pub symbol: String,
    pub value: Decimal,
    pub percentage: Decimal,
}

impl PortfolioAllocation {
    /// Builds an allocation of `value` dollars, `percentage` percent of equity.
    pub fn new(symbol: impl Into<String>, value: Decimal, percentage: Decimal) -> Self {
        Self {
            symbol: symbol.into(),
            value,
            percentage,
        }
    }
}
