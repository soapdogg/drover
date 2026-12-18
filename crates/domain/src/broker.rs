//! The single seam between domain logic and the outside world.

use crate::cash::CashMovement;
use crate::model::{Account, BarsBySymbol, Fill, Position};
use async_trait::async_trait;
use std::collections::BTreeMap;

/// Everything Drover asks of a brokerage: balances, positions, orders, account
/// history, the trading calendar and market data.
#[async_trait]
pub trait Broker: Send + Sync {
    /// The account's current equity, buying power and cash.
    async fn get_account(&self) -> anyhow::Result<Account>;

    /// Every open position.
    async fn get_positions(&self) -> anyhow::Result<Vec<Position>>;

    /// Places a notional market BUY (day order). Returns the client order id.
    /// `notional` is in dollars at any precision; the implementation rounds it
    /// to what the broker accepts (whole cents for Alpaca).
    async fn place_market_buy(&self, symbol: &str, notional: f64) -> anyhow::Result<String>;

    /// Places a notional market SELL (day order). Returns the client order id.
    /// `notional` is in dollars at any precision; the implementation rounds it
    /// to what the broker accepts (whole cents for Alpaca).
    async fn place_market_sell(&self, symbol: &str, notional: f64) -> anyhow::Result<String>;

    /// Closes the entire position.
    async fn liquidate_position(&self, symbol: &str) -> anyhow::Result<()>;

    /// Every booked change in cash dated on/after `date` (YYYY-MM-DD), oldest
    /// first: transfers, fills, fees, dividends, interest. It has to be all of
    /// them, since cash they don't explain is taken for a withdrawal (see
    /// [`crate::cash`]).
    async fn get_cash_movements(&self, date: &str) -> anyhow::Result<Vec<CashMovement>>;

    /// Every booked deposit and withdrawal since the account opened, oldest
    /// first.
    async fn get_transfers(&self) -> anyhow::Result<Vec<CashMovement>>;

    /// All trade fills on/after `date` (YYYY-MM-DD), for tax-lot reconstruction.
    /// Chronological (oldest first); empty when the account has no fills.
    async fn get_fills(&self, date: &str) -> anyhow::Result<Vec<Fill>>;

    /// Trading calendar: map of date (YYYY-MM-DD) -> close time ("16:00" / "13:00").
    /// A date absent from the map is a holiday.
    async fn get_close_hours(
        &self,
        start_date: &str,
        end_date: &str,
    ) -> anyhow::Result<BTreeMap<String, String>>;

    /// Daily bars per symbol, descending (index 0 = most recent).
    /// Defaults to roughly one year of history when `start_date` is None.
    async fn get_daily_bars(
        &self,
        symbols: &[String],
        start_date: Option<&str>,
        end_date: Option<&str>,
    ) -> anyhow::Result<BarsBySymbol>;

    /// Intraday bars per symbol, ascending by time, with the full RFC3339
    /// timestamp preserved (the daily variant keeps only the date). `timeframe`
    /// is an Alpaca timeframe string — "1Min", "5Min", "1Hour". `start`/`end` are
    /// RFC3339 instants. Uses the free IEX feed, so during market hours the most
    /// recent ~15 minutes of bars may not be available yet.
    async fn get_intraday_bars(
        &self,
        symbols: &[String],
        timeframe: &str,
        start: &str,
        end: Option<&str>,
    ) -> anyhow::Result<BarsBySymbol>;

    /// Each symbol's official closing price: its closing-auction print on the
    /// consolidated tape, from the trades reported in the seconds after
    /// `close` (an RFC3339 instant). Neither minute bar carries it — the last
    /// regular-session minute stops short of the auction, and the bell's own
    /// minute mixes it with after-hours trades. Same 15-minute delay as
    /// [`Broker::get_consolidated_bars`]. A symbol without an auction print is
    /// absent; a broker without it reports none.
    async fn get_official_closes(
        &self,
        _symbols: &[String],
        _close: &str,
    ) -> anyhow::Result<BTreeMap<String, f64>> {
        Ok(BTreeMap::new())
    }

    /// Intraday bars from the consolidated tape (every exchange, SIP), ascending
    /// by time with full RFC3339 timestamps — the prices official closes are
    /// set from, where [`Broker::get_intraday_bars`] sees IEX's trades alone.
    /// The free data plan serves this tape only for bars more than 15 minutes
    /// old, so `end` must be at least that far in the past or the call fails.
    /// A broker without it reports nothing, and callers fall back to the IEX
    /// tape or the broker's own marks.
    async fn get_consolidated_bars(
        &self,
        _symbols: &[String],
        _timeframe: &str,
        _start: &str,
        _end: &str,
    ) -> anyhow::Result<BarsBySymbol> {
        Ok(BarsBySymbol::new())
    }
}
