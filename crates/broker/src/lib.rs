//! Alpaca REST broker, implementing the domain [`Broker`] trait.

use async_trait::async_trait;
use chrono::{DateTime, Duration as ChronoDuration, NaiveDate, Utc};
use domain::broker::Broker;
use domain::cash::{CashKind, CashMovement};
use domain::indicators::trim_decimals;
use domain::model::{Account, AggregateBar, BarsBySymbol, Fill, Position};
use serde::Deserialize;
use std::collections::BTreeMap;

/// Alpaca's paper-trading API: simulated orders against real prices.
pub const PAPER_TRADING_HOST: &str = "https://paper-api.alpaca.markets";
/// Alpaca's live-trading API: real orders with real money.
pub const LIVE_TRADING_HOST: &str = "https://api.alpaca.markets";
/// Alpaca's market-data API, the same for paper and live accounts.
pub const MARKET_DATA_HOST: &str = "https://data.alpaca.markets";

const KEY_HEADER: &str = "APCA-API-KEY-ID";
const SECRET_HEADER: &str = "APCA-API-SECRET-KEY";
const TIMEFRAME: &str = "1Day";

/// A [`Broker`] over Alpaca's REST API, authenticated with an API key pair.
pub struct AlpacaBroker {
    http: reqwest::Client,
    trading_host: String,
    data_host: String,
    key_id: String,
    secret_key: String,
}

impl AlpacaBroker {
    /// A client for the live API when `live` is true, otherwise paper.
    pub fn new(key_id: String, secret_key: String, live: bool) -> Self {
        let trading_host = if live {
            LIVE_TRADING_HOST
        } else {
            PAPER_TRADING_HOST
        };
        Self::with_hosts(
            key_id,
            secret_key,
            trading_host.to_string(),
            MARKET_DATA_HOST.to_string(),
        )
    }

    /// Host-injectable constructor for tests.
    pub fn with_hosts(
        key_id: String,
        secret_key: String,
        trading_host: String,
        data_host: String,
    ) -> Self {
        Self {
            http: reqwest::Client::new(),
            trading_host,
            data_host,
            key_id,
            secret_key,
        }
    }

    /// Every account activity matching `filter`, oldest first, across all pages.
    async fn activities(&self, filter: (&str, &str)) -> anyhow::Result<Vec<CashMovement>> {
        const PAGE_SIZE: usize = 100;
        let mut movements = Vec::new();
        let mut page_token: Option<String> = None;
        loop {
            let mut query: Vec<(&str, String)> = vec![
                (filter.0, filter.1.to_string()),
                ("direction", "asc".to_string()),
                ("page_size", PAGE_SIZE.to_string()),
            ];
            if let Some(token) = &page_token {
                query.push(("page_token", token.clone()));
            }
            let response = Self::check(
                self.auth(
                    self.http
                        .get(format!("{}/v2/account/activities", self.trading_host))
                        .query(&query),
                )
                .send()
                .await?,
            )
            .await?;
            let page: Vec<ActivityResponse> = response.json().await?;
            let count = page.len();
            page_token = page.last().and_then(|a| a.id.clone());
            for activity in page {
                movements.extend(activity.into_movement()?);
            }
            if count < PAGE_SIZE || page_token.is_none() {
                break;
            }
        }
        Ok(movements)
    }

    fn auth(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        request
            .header(KEY_HEADER, &self.key_id)
            .header(SECRET_HEADER, &self.secret_key)
            .header("Accept", "application/json")
    }

    async fn check(response: reqwest::Response) -> anyhow::Result<reqwest::Response> {
        let status = response.status();
        if status.is_success() {
            Ok(response)
        } else {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("Alpaca API error {status}: {body}")
        }
    }

    async fn place_order(&self, symbol: &str, notional: f64, side: &str) -> anyhow::Result<String> {
        // Notional is trimmed to 2 decimals
        let trimmed = trim_decimals(notional, 2);
        let client_order_id = uuid::Uuid::new_v4().to_string();
        tracing::info!("Placing market {side} order symbol={symbol}, notional={trimmed}");

        let body = serde_json::json!({
            "symbol": symbol,
            "notional": trimmed,
            "side": side,
            "type": "market",
            "time_in_force": "day",
            "client_order_id": client_order_id,
        });

        let response = Self::check(
            self.auth(self.http.post(format!("{}/v2/orders", self.trading_host)))
                .json(&body)
                .send()
                .await?,
        )
        .await?;

        let order: OrderResponse = response.json().await?;
        tracing::info!(
            "Placed market {side} orderId={}, status={}, symbol={symbol}, notional={trimmed}",
            order.id,
            order.status
        );
        Ok(client_order_id)
    }

    /// Request windows are built at midnight with a  FIXED -05:00 offset, ignoring DST.
    fn to_offset_datetime(date: &str) -> String {
        format!("{date}T00:00:00-05:00")
    }

    /// Shared aggregates fetch: paginates the bars endpoint and converts rows.
    /// `start`/`end` are already-formatted datetime strings. `keep_time`
    /// preserves the full RFC3339 timestamp (intraday) rather than truncating to
    /// the date (daily). Returns per-symbol series in ascending time order.
    #[allow(clippy::too_many_arguments)]
    async fn fetch_bars(
        &self,
        symbols: &[String],
        timeframe: &str,
        start: &str,
        end: Option<&str>,
        sort: &str,
        feed: Option<&str>,
        keep_time: bool,
    ) -> anyhow::Result<BarsBySymbol> {
        let mut bars_by_symbol: BTreeMap<String, Vec<AggregateBar>> = BTreeMap::new();
        let mut page_token: Option<String> = None;

        loop {
            let mut query: Vec<(String, String)> = vec![
                ("symbols".to_string(), symbols.join(",")),
                ("timeframe".to_string(), timeframe.to_string()),
                ("start".to_string(), start.to_string()),
                ("adjustment".to_string(), "all".to_string()),
                ("sort".to_string(), sort.to_string()),
                ("limit".to_string(), "10000".to_string()),
            ];
            if let Some(end) = end {
                query.push(("end".to_string(), end.to_string()));
            }
            // The free plan serves intraday bars off IEX; without this it 403s
            // on the (paid) SIP feed. Daily bars pass None and take the default.
            if let Some(feed) = feed {
                query.push(("feed".to_string(), feed.to_string()));
            }
            if let Some(token) = &page_token {
                query.push(("page_token".to_string(), token.clone()));
            }

            let response = Self::check(
                self.auth(
                    self.http
                        .get(format!("{}/v2/stocks/bars", self.data_host))
                        .query(&query),
                )
                .send()
                .await?,
            )
            .await?;
            let page: BarsPageResponse = response.json().await?;

            for (symbol, bars) in page.bars {
                let converted = bars.into_iter().map(|b| AggregateBar {
                    // Timestamps arrive as RFC3339 UTC (e.g. 2026-01-02T05:00:00Z).
                    // Daily bars keep only the date; intraday
                    // needs the time to place a point on the session clock.
                    timestamp: if keep_time {
                        b.t.clone()
                    } else {
                        b.t.chars().take(10).collect()
                    },
                    close: b.c,
                    high: b.h,
                    low: b.l,
                });
                bars_by_symbol.entry(symbol).or_default().extend(converted);
            }

            match page.next_page_token {
                Some(token) if !token.is_empty() => page_token = Some(token),
                _ => break,
            }
        }

        Ok(bars_by_symbol.into_iter().collect())
    }

    fn default_bars_start() -> String {
        let one_year_ago = Utc::now().date_naive() - ChronoDuration::days(365);
        one_year_ago.format("%Y-%m-%d").to_string()
    }
}

#[derive(Deserialize)]
struct OrderResponse {
    #[serde(default)]
    id: String,
    #[serde(default)]
    status: String,
}

#[derive(Deserialize)]
struct AccountResponse {
    equity: String,
    buying_power: String,
    cash: String,
}

#[derive(Deserialize)]
struct PositionResponse {
    symbol: String,
    qty: String,
    current_price: String,
    /// Prior session close. Alpaca sends it as a string; absent or unparsable
    /// leaves the day's move unknown rather than failing the whole call.
    #[serde(default)]
    lastday_price: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct ActivityResponse {
    id: Option<String>,
    activity_type: Option<String>,
    status: Option<String>,
    // Everything but a fill.
    net_amount: Option<String>,
    date: Option<String>,
    created_at: Option<String>,
    // A fill.
    side: Option<String>,
    qty: Option<String>,
    price: Option<String>,
    transaction_time: Option<String>,
}

impl ActivityResponse {
    /// The change in cash this activity records. `Ok(None)` for one that never
    /// happened; an error for one that can't be read, because a movement left
    /// out would look like a withdrawal.
    fn into_movement(self) -> anyhow::Result<Option<CashMovement>> {
        if matches!(
            self.status.as_deref(),
            Some("canceled" | "cancelled" | "rejected")
        ) {
            return Ok(None);
        }
        let number = |field: Option<String>, name: &str| -> anyhow::Result<f64> {
            field
                .as_deref()
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| {
                    anyhow::anyhow!("account activity {:?} has no readable {name}", self.id)
                })
        };
        if self.activity_type.as_deref() == Some("FILL") {
            let value = number(self.qty, "qty")? * number(self.price, "price")?;
            let booked_at = self.transaction_time.unwrap_or_default();
            return Ok(Some(CashMovement {
                kind: CashKind::Trade,
                day: booked_at.chars().take(10).collect(),
                booked_at,
                // "sell" and "sell_short" both raise cash.
                amount: match self.side.as_deref() {
                    Some(side) if side.starts_with("sell") => value,
                    _ => -value,
                },
            }));
        }
        let amount = number(self.net_amount, "net_amount")?;
        // A transfer's sign comes from its type, whatever sign the amount was
        // reported with: money out must never read as money in.
        let (kind, amount) = match self.activity_type.as_deref() {
            Some("CSD") => (CashKind::Transfer, amount.abs()),
            Some("CSW") => (CashKind::Transfer, -amount.abs()),
            Some("FEE") => (CashKind::Fee, amount),
            _ => (CashKind::Other, amount),
        };
        Ok(Some(CashMovement {
            kind,
            booked_at: self.created_at.unwrap_or_default(),
            day: self.date.unwrap_or_default(),
            amount,
        }))
    }
}

#[derive(Deserialize)]
struct FillResponse {
    #[serde(default)]
    id: String,
    #[serde(default)]
    symbol: Option<String>,
    #[serde(default)]
    side: Option<String>,
    #[serde(default)]
    qty: Option<String>,
    #[serde(default)]
    price: Option<String>,
    #[serde(default)]
    transaction_time: Option<String>,
}

impl FillResponse {
    /// Converts a FILL activity into a domain [`Fill`], dropping any row missing
    /// the fields tax-lot math needs (symbol, side, parseable qty/price/time).
    fn into_fill(self) -> Option<Fill> {
        let symbol = self.symbol?;
        let side = self.side?;
        let quantity: f64 = self.qty?.parse().ok()?;
        let price: f64 = self.price?.parse().ok()?;
        // Keep the date portion only, matching how bars are handled.
        let traded_on: String = self.transaction_time?.chars().take(10).collect();
        if traded_on.len() != 10 {
            return None;
        }
        Some(Fill {
            symbol,
            side,
            quantity,
            price,
            traded_on,
        })
    }
}

#[derive(Deserialize)]
struct CalendarDayResponse {
    date: String,
    close: String,
}

#[derive(Deserialize)]
struct BarResponse {
    t: String,
    c: f64,
    h: f64,
    l: f64,
}

/// Seconds after the bell to read trades in for the closing auction: the
/// listing market reports its cross within about a second.
const AUCTION_WINDOW_SECS: i64 = 15;

#[derive(Deserialize)]
struct TradesPageResponse {
    #[serde(default)]
    trades: Option<BTreeMap<String, Vec<TradeResponse>>>,
    #[serde(default)]
    next_page_token: Option<String>,
}

#[derive(Deserialize)]
struct TradeResponse {
    p: f64,
    s: f64,
    #[serde(default)]
    c: Option<Vec<String>>,
}

/// The official close among the trades printed just after the bell: the
/// closing-auction print (condition "6"), largest by size. Several exchanges
/// report a "6" print, but only the listing market's cross is the official
/// close, and it is by far the largest: tens of thousands of shares on the
/// listing exchange against a hundred or so on another.
fn closing_auction_price(trades: &[TradeResponse]) -> Option<f64> {
    trades
        .iter()
        .filter(|t| t.c.as_ref().is_some_and(|c| c.iter().any(|c| c == "6")))
        .max_by(|a, b| a.s.total_cmp(&b.s))
        .map(|t| t.p)
}

#[derive(Deserialize)]
struct BarsPageResponse {
    #[serde(default)]
    bars: BTreeMap<String, Vec<BarResponse>>,
    #[serde(default)]
    next_page_token: Option<String>,
}

#[async_trait]
impl Broker for AlpacaBroker {
    async fn get_account(&self) -> anyhow::Result<Account> {
        let response = Self::check(
            self.auth(self.http.get(format!("{}/v2/account", self.trading_host)))
                .send()
                .await?,
        )
        .await?;
        let account: AccountResponse = response.json().await?;
        Ok(Account {
            equity: account.equity.parse()?,
            buying_power: account.buying_power.parse()?,
            cash: account.cash.parse()?,
        })
    }

    async fn get_positions(&self) -> anyhow::Result<Vec<Position>> {
        let response = Self::check(
            self.auth(self.http.get(format!("{}/v2/positions", self.trading_host)))
                .send()
                .await?,
        )
        .await?;
        let positions: Vec<PositionResponse> = response.json().await?;
        positions
            .into_iter()
            .map(|p| {
                Ok(Position {
                    symbol: p.symbol,
                    quantity: p.qty.parse()?,
                    current_price: p.current_price.parse()?,
                    lastday_price: p
                        .lastday_price
                        .as_deref()
                        .and_then(|v| v.parse::<f64>().ok())
                        .filter(|v| v.is_finite() && *v > 0.0),
                })
            })
            .collect()
    }

    async fn place_market_buy(&self, symbol: &str, notional: f64) -> anyhow::Result<String> {
        self.place_order(symbol, notional, "buy").await
    }

    async fn place_market_sell(&self, symbol: &str, notional: f64) -> anyhow::Result<String> {
        self.place_order(symbol, notional, "sell").await
    }

    async fn liquidate_position(&self, symbol: &str) -> anyhow::Result<()> {
        tracing::info!("Liquidating Position: {symbol}");
        let response = Self::check(
            self.auth(
                self.http
                    .delete(format!("{}/v2/positions/{symbol}", self.trading_host)),
            )
            .send()
            .await?,
        )
        .await?;
        let order: OrderResponse = response.json().await.unwrap_or(OrderResponse {
            id: String::new(),
            status: String::new(),
        });
        tracing::info!(
            "Liquidate Response: Symbol={symbol}, Status={}",
            order.status
        );
        Ok(())
    }

    async fn get_cash_movements(&self, date: &str) -> anyhow::Result<Vec<CashMovement>> {
        // `after` only filters to the day (checked against the live API), so
        // callers that need a finer cut compare `booked_at` themselves.
        self.activities(("after", &Self::to_offset_datetime(date)))
            .await
    }

    async fn get_transfers(&self) -> anyhow::Result<Vec<CashMovement>> {
        self.activities(("activity_types", "CSD,CSW")).await
    }

    async fn get_fills(&self, date: &str) -> anyhow::Result<Vec<Fill>> {
        // Activities are paginated by passing the previous page's last id as
        // `page_token`; the default `desc` direction yields newest-first, so we
        // collect every page first.
        const PAGE_SIZE: usize = 100;
        let mut raw: Vec<FillResponse> = Vec::new();
        let mut page_token: Option<String> = None;

        loop {
            let mut query: Vec<(String, String)> = vec![
                ("after".to_string(), Self::to_offset_datetime(date)),
                ("page_size".to_string(), PAGE_SIZE.to_string()),
            ];
            if let Some(token) = &page_token {
                query.push(("page_token".to_string(), token.clone()));
            }

            let response = Self::check(
                self.auth(
                    self.http
                        .get(format!("{}/v2/account/activities/FILL", self.trading_host))
                        .query(&query),
                )
                .send()
                .await?,
            )
            .await?;
            let page: Vec<FillResponse> = response.json().await?;
            let count = page.len();
            let next_token = page.last().map(|f| f.id.clone());

            raw.extend(page);

            match next_token {
                Some(token) if count == PAGE_SIZE && !token.is_empty() => page_token = Some(token),
                _ => break,
            }
        }

        // Sort by the full transaction time (before truncating to date) so a
        // same-day buy-then-sell of one symbol replays in execution order.
        raw.sort_by(|a, b| a.transaction_time.cmp(&b.transaction_time));
        Ok(raw
            .into_iter()
            .filter_map(FillResponse::into_fill)
            .collect())
    }

    async fn get_close_hours(
        &self,
        start_date: &str,
        end_date: &str,
    ) -> anyhow::Result<BTreeMap<String, String>> {
        let response = Self::check(
            self.auth(
                self.http
                    .get(format!("{}/v2/calendar", self.trading_host))
                    .query(&[
                        ("start", Self::to_offset_datetime(start_date)),
                        ("end", Self::to_offset_datetime(end_date)),
                    ]),
            )
            .send()
            .await?,
        )
        .await?;
        let days: Vec<CalendarDayResponse> = response.json().await?;
        Ok(days.into_iter().map(|d| (d.date, d.close)).collect())
    }

    async fn get_daily_bars(
        &self,
        symbols: &[String],
        start_date: Option<&str>,
        end_date: Option<&str>,
    ) -> anyhow::Result<BarsBySymbol> {
        let start = start_date
            .map(str::to_string)
            .unwrap_or_else(Self::default_bars_start);
        let end = end_date.map(Self::to_offset_datetime);
        let mut out = self
            .fetch_bars(
                symbols,
                TIMEFRAME,
                &Self::to_offset_datetime(&start),
                end.as_deref(),
                "desc",
                None,
                false,
            )
            .await?;
        // Daily contract: descending (index 0 = most recent).
        for bars in out.values_mut() {
            bars.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));
        }
        Ok(out)
    }

    async fn get_intraday_bars(
        &self,
        symbols: &[String],
        timeframe: &str,
        start: &str,
        end: Option<&str>,
    ) -> anyhow::Result<BarsBySymbol> {
        let mut out = self
            .fetch_bars(symbols, timeframe, start, end, "asc", Some("iex"), true)
            .await?;
        // Ascending by time, the natural order for plotting a session.
        for bars in out.values_mut() {
            bars.sort_by(|a, b| a.timestamp.cmp(&b.timestamp));
        }
        Ok(out)
    }

    async fn get_official_closes(
        &self,
        symbols: &[String],
        close: &str,
    ) -> anyhow::Result<BTreeMap<String, f64>> {
        if symbols.is_empty() {
            return Ok(BTreeMap::new());
        }
        let bell = DateTime::parse_from_rfc3339(close)?.with_timezone(&Utc);
        let end = bell + ChronoDuration::seconds(AUCTION_WINDOW_SECS);
        let stamp = |t: DateTime<Utc>| t.to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
        let mut prints: BTreeMap<String, Vec<TradeResponse>> = BTreeMap::new();
        let mut page_token: Option<String> = None;
        loop {
            let mut query: Vec<(String, String)> = vec![
                ("symbols".to_string(), symbols.join(",")),
                ("start".to_string(), stamp(bell)),
                ("end".to_string(), stamp(end)),
                ("feed".to_string(), "sip".to_string()),
                ("limit".to_string(), "10000".to_string()),
            ];
            if let Some(token) = &page_token {
                query.push(("page_token".to_string(), token.clone()));
            }
            let response = Self::check(
                self.auth(
                    self.http
                        .get(format!("{}/v2/stocks/trades", self.data_host))
                        .query(&query),
                )
                .send()
                .await?,
            )
            .await?;
            let page: TradesPageResponse = response.json().await?;
            for (symbol, trades) in page.trades.unwrap_or_default() {
                prints.entry(symbol).or_default().extend(trades);
            }
            match page.next_page_token {
                Some(token) if !token.is_empty() => page_token = Some(token),
                _ => break,
            }
        }
        Ok(prints
            .into_iter()
            .filter_map(|(symbol, trades)| closing_auction_price(&trades).map(|p| (symbol, p)))
            .collect())
    }

    async fn get_consolidated_bars(
        &self,
        symbols: &[String],
        timeframe: &str,
        start: &str,
        end: &str,
    ) -> anyhow::Result<BarsBySymbol> {
        let mut out = self
            .fetch_bars(
                symbols,
                timeframe,
                start,
                Some(end),
                "asc",
                Some("sip"),
                true,
            )
            .await?;
        for bars in out.values_mut() {
            bars.sort_by(|a, b| a.timestamp.cmp(&b.timestamp));
        }
        Ok(out)
    }
}

/// Concurrently fetch each symbol's bars
pub async fn fetch_bars_concurrently(
    broker: &dyn Broker,
    symbols: &[String],
) -> anyhow::Result<BarsBySymbol> {
    let futures = symbols.iter().map(|symbol| {
        let symbol = symbol.clone();
        async move {
            let bars = broker
                .get_daily_bars(std::slice::from_ref(&symbol), None, None)
                .await?;
            anyhow::Ok((symbol, bars))
        }
    });

    let results = futures::future::join_all(futures).await;
    let mut all = BarsBySymbol::new();
    for result in results {
        let (symbol, mut bars) = result?;
        if let Some(series) = bars.remove(&symbol) {
            all.insert(symbol, series);
        } else {
            anyhow::bail!("Alpaca returned no bars for {symbol}");
        }
    }
    Ok(all)
}

/// Sanity check used by callers before evaluating a strategy.
pub fn validate_date(date: &str) -> anyhow::Result<NaiveDate> {
    Ok(NaiveDate::parse_from_str(date, "%Y-%m-%d")?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn print(p: f64, s: f64, c: &[&str]) -> TradeResponse {
        TradeResponse {
            p,
            s,
            c: Some(c.iter().map(|c| c.to_string()).collect()),
        }
    }

    #[test]
    fn the_official_close_is_the_largest_closing_auction_print() {
        // Just after the bell: an after-hours trade, another exchange's small
        // closing print, the listing market's cross, and its official-close
        // report.
        let trades = [
            print(25.40, 300.0, &["@", "T"]),
            print(25.31, 100.0, &["@", "6"]),
            print(25.35, 41_500.0, &["@", "6", "X"]),
            print(25.35, 41_500.0, &["@", "M"]),
            print(25.50, 60_000.0, &["@", "T"]),
        ];
        assert_eq!(closing_auction_price(&trades), Some(25.35));
    }

    #[test]
    fn no_auction_print_means_no_official_close() {
        let trades = [print(10.0, 100.0, &["@"]), print(10.1, 50.0, &["@", "M"])];
        assert_eq!(closing_auction_price(&trades), None);
        assert_eq!(
            closing_auction_price(&[TradeResponse {
                p: 1.0,
                s: 1.0,
                c: None
            }]),
            None
        );
    }
}
