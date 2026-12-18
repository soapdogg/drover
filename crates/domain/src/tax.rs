//! Estimated capital-gains taxes, reconstructed from the account's trade fills.
//!
//! Brokers report fills but not gains, so we rebuild cost-basis lots ourselves:
//! buys push lots onto a per-symbol FIFO queue, sells consume the oldest lots
//! and realize `(sell_price − lot_price) × qty`. Realized gains whose *sale*
//! falls in the current tax year are this year's taxable amount; the lots still
//! open at the end value the *unrealized* gain against current prices ("tax if
//! liquidated today"). Each lot is classed short- or long-term by its holding
//! period, so long-term gains are counted rather than assumed away.
//!
//! Wash sales are intentionally ignored. This is a planning estimate for the
//! daily email, not tax advice, and not a substitute for your broker's 1099.

use crate::model::{Fill, Position};
use chrono::{Datelike, Months, NaiveDate};
use std::collections::{BTreeMap, VecDeque};

/// Long-term means held more than a year: sold after the first anniversary of
/// the purchase. A sale on the anniversary is still short-term, leap day or not.
fn is_long_term(acquired: NaiveDate, on: NaiveDate) -> bool {
    acquired
        .checked_add_months(Months::new(12))
        .is_some_and(|anniversary| on > anniversary)
}

/// Realized (year-to-date) and unrealized capital gains, split by holding term.
#[derive(Debug, Clone, PartialEq)]
pub struct TaxEstimate {
    /// The tax year: the year of the `today` passed to [`estimate_taxes`].
    pub year: i32,
    /// Gains realized this tax year on lots held a year or less, in dollars.
    pub realized_short_term: f64,
    /// Gains realized this tax year on lots held more than a year.
    pub realized_long_term: f64,
    /// Gains on open lots held a year or less, at current prices.
    pub unrealized_short_term: f64,
    /// Gains on open lots held more than a year, at current prices.
    pub unrealized_long_term: f64,
    /// Marginal short-term rate the dollar estimates below are struck at,
    /// as passed to [`estimate_taxes`].
    pub short_term_rate: f64,
}

impl TaxEstimate {
    /// This year's realized gains, short- and long-term together.
    pub fn realized_total(&self) -> f64 {
        self.realized_short_term + self.realized_long_term
    }

    /// Gains on the open lots, short- and long-term together.
    pub fn unrealized_total(&self) -> f64 {
        self.unrealized_short_term + self.unrealized_long_term
    }

    /// Combined gain/loss if every open position were realized today.
    pub fn liquidated_total(&self) -> f64 {
        self.realized_total() + self.unrealized_total()
    }

    /// Estimated tax on this year's realized short-term gains.
    pub fn estimated_tax(&self) -> f64 {
        self.realized_short_term * self.short_term_rate
    }

    /// Tax effect of the currently-unrealized short-term P&L. Negative when the
    /// open book is at a loss (a harvest that would reduce the bill).
    pub fn unrealized_tax(&self) -> f64 {
        self.unrealized_short_term * self.short_term_rate
    }

    /// Total short-term tax for the year if every open position were sold today:
    /// realized YTD plus the currently-unrealized short-term P&L.
    pub fn tax_if_liquidated(&self) -> f64 {
        (self.realized_short_term + self.unrealized_short_term) * self.short_term_rate
    }

    /// Tax on every gain — realized YTD and open unrealized — if liquidated today,
    /// short-term gains at the configured rate and long-term gains at
    /// `long_term_rate`. Unlike [`Self::tax_if_liquidated`], this doesn't drop the
    /// long-term component.
    ///
    /// A loss on one side offsets a gain on the other first, as on a tax return,
    /// and a net gain that remains is taxed at the rate of the side it comes
    /// from. A net loss is negative: it offsets ordinary income, so it is valued
    /// at the short-term rate (the yearly cap on that deduction and loss
    /// carry-forward are not modeled).
    pub fn total_tax_if_liquidated(&self, long_term_rate: f64) -> f64 {
        let short = self.realized_short_term + self.unrealized_short_term;
        let long = self.realized_long_term + self.unrealized_long_term;
        let net = short + long;
        if net < 0.0 {
            return net * self.short_term_rate;
        }
        if short >= 0.0 && long >= 0.0 {
            return short * self.short_term_rate + long * long_term_rate;
        }
        // Opposite signs and a net gain: the gain side sets the rate.
        if short > 0.0 {
            net * self.short_term_rate
        } else {
            net * long_term_rate
        }
    }

    /// Blended effective rate the tax bill would claim from total gains if
    /// realized today — the fraction of gains lost to tax. Zero when the book is
    /// at a net loss (the harvest benefit is not modeled). Clamped to [0, 1].
    pub fn effective_rate(&self, long_term_rate: f64) -> f64 {
        let gain = self.liquidated_total();
        if gain <= f64::EPSILON {
            0.0
        } else {
            (self.total_tax_if_liquidated(long_term_rate) / gain).clamp(0.0, 1.0)
        }
    }

    /// The configured rate as a percent label for the report header. Keeps any
    /// fractional part so the header can't disagree with the dollars beneath it
    /// (23.8% must not render as "24%" next to figures struck at 23.8%).
    pub fn rate_label(&self) -> String {
        format_rate_label(self.short_term_rate)
    }

    /// Any long-term component means the flat short-term estimate understates
    /// the picture and the caller should surface it.
    pub fn has_long_term(&self) -> bool {
        self.realized_long_term.abs() > 0.005 || self.unrealized_long_term.abs() > 0.005
    }
}

/// A rate fraction as a percent label, keeping a meaningful fractional part so
/// it can't disagree with figures struck at it (23.8% must not render "24%").
pub fn format_rate_label(rate: f64) -> String {
    let pct = rate * 100.0;
    if (pct - pct.round()).abs() < 1e-9 {
        return format!("{pct:.0}%");
    }
    let trimmed = format!("{pct:.2}");
    format!("{}%", trimmed.trim_end_matches('0').trim_end_matches('.'))
}

/// A fill's direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    SellShort,
    Buy,
    Sell,
}

#[derive(Debug, Clone)]
struct Lot {
    quantity: f64,
    price: f64,
    acquired: NaiveDate,
}

/// Reconstructs tax lots from `fills` and reports realized gains for
/// the tax year of `today` plus unrealized gains on the still-open lots, priced
/// at each position's current price. `short_term_rate` is the marginal rate the
/// dollar estimates are struck at. None when no fill can be read, or when the
/// fills are out of order.
///
/// A fill's side is `buy`, `sell` or `sell_short`, in any case, and its date is
/// the trade's `YYYY-MM-DD` on the exchange's calendar: a broker client converts
/// timestamps, since a UTC date can be a day late. Fills with another side or
/// no readable date are skipped. Short positions are not taxed: a short sale
/// closes no lot, and the buy that covers it opens none.
///
/// Fills replay in the order given, and each symbol's fills must come in the
/// order they executed (symbols may interleave). A date alone can't recover
/// that order within a day, so nothing is re-sorted; a symbol whose dates go
/// backwards means the order is wrong, and gives no estimate rather than a
/// wrong one. That drops the whole estimate, not just that symbol: a partial
/// one would understate the tax without saying so.
pub fn estimate_taxes(
    fills: &[Fill],
    positions: &[Position],
    today: &str,
    short_term_rate: f64,
) -> Option<TaxEstimate> {
    if fills.is_empty() {
        return None;
    }
    let today = NaiveDate::parse_from_str(today, "%Y-%m-%d").ok()?;
    let year = today.year();

    let side_of = |fill: &Fill| {
        if fill.side.eq_ignore_ascii_case("buy") {
            Some(Side::Buy)
        } else if fill.side.eq_ignore_ascii_case("sell") {
            Some(Side::Sell)
        } else if fill.side.eq_ignore_ascii_case("sell_short") {
            Some(Side::SellShort)
        } else {
            None
        }
    };
    let ordered: Vec<(NaiveDate, Side, &Fill)> = fills
        .iter()
        .filter_map(|fill| {
            let date = NaiveDate::parse_from_str(&fill.traded_on, "%Y-%m-%d").ok()?;
            Some((date, side_of(fill)?, fill))
        })
        .collect();
    if ordered.is_empty() {
        return None;
    }
    let mut last_date: BTreeMap<&str, NaiveDate> = BTreeMap::new();
    for (date, _, fill) in &ordered {
        let last = last_date.entry(fill.symbol.as_str()).or_insert(*date);
        if date < last {
            return None;
        }
        *last = *date;
    }

    let mut lots: BTreeMap<String, VecDeque<Lot>> = BTreeMap::new();
    // Shares sold short and not yet covered, per symbol.
    let mut short: BTreeMap<&str, f64> = BTreeMap::new();
    let mut realized_short_term = 0.0;
    let mut realized_long_term = 0.0;

    for (date, side, fill) in ordered {
        let queue = lots.entry(fill.symbol.clone()).or_default();
        match side {
            Side::SellShort => *short.entry(fill.symbol.as_str()).or_default() += fill.quantity,
            Side::Buy => {
                let open_short = short.entry(fill.symbol.as_str()).or_default();
                let covered = fill.quantity.min(*open_short);
                *open_short -= covered;
                let quantity = fill.quantity - covered;
                if quantity > 1e-9 {
                    queue.push_back(Lot {
                        quantity,
                        price: fill.price,
                        acquired: date,
                    });
                }
            }
            Side::Sell => {
                let mut remaining = fill.quantity;
                while remaining > 1e-9 {
                    let Some(lot) = queue.front_mut() else {
                        break; // more sold than we have basis for; skip the excess
                    };
                    let matched = remaining.min(lot.quantity);
                    let gain = (fill.price - lot.price) * matched;
                    if date.year() == year {
                        if is_long_term(lot.acquired, date) {
                            realized_long_term += gain;
                        } else {
                            realized_short_term += gain;
                        }
                    }
                    lot.quantity -= matched;
                    remaining -= matched;
                    if lot.quantity <= 1e-9 {
                        queue.pop_front();
                    }
                }
            }
        }
    }

    let price_of: BTreeMap<&str, f64> = positions
        .iter()
        .map(|p| (p.symbol.as_str(), p.current_price))
        .collect();
    let mut unrealized_short_term = 0.0;
    let mut unrealized_long_term = 0.0;
    for (symbol, queue) in &lots {
        let Some(&price) = price_of.get(symbol.as_str()) else {
            continue; // no live position to value against
        };
        for lot in queue {
            let gain = (price - lot.price) * lot.quantity;
            if is_long_term(lot.acquired, today) {
                unrealized_long_term += gain;
            } else {
                unrealized_short_term += gain;
            }
        }
    }

    Some(TaxEstimate {
        year,
        realized_short_term,
        realized_long_term,
        unrealized_short_term,
        unrealized_long_term,
        short_term_rate,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fixture rate; the assertions below are struck at this, not at any
    /// particular real-world bracket.
    const TEST_RATE: f64 = 0.35;

    fn fill(symbol: &str, side: &str, quantity: f64, price: f64, traded_on: &str) -> Fill {
        Fill {
            symbol: symbol.into(),
            side: side.into(),
            quantity,
            price,
            traded_on: traded_on.into(),
        }
    }

    fn position(symbol: &str, quantity: f64, current_price: f64) -> Position {
        Position {
            symbol: symbol.into(),
            quantity,
            current_price,
            lastday_price: None,
        }
    }

    #[test]
    fn rate_label_keeps_fractional_percentages() {
        let at = |rate: f64| TaxEstimate {
            year: 2026,
            realized_short_term: 0.0,
            realized_long_term: 0.0,
            unrealized_short_term: 0.0,
            unrealized_long_term: 0.0,
            short_term_rate: rate,
        };
        assert_eq!(at(0.24).rate_label(), "24%");
        assert_eq!(at(0.238).rate_label(), "23.8%"); // NIIT-inclusive
        assert_eq!(at(0.325).rate_label(), "32.5%"); // must not round to 32%
        assert_eq!(at(0.0).rate_label(), "0%");
    }

    #[test]
    fn none_without_fills() {
        assert!(estimate_taxes(&[], &[], "2026-06-15", TEST_RATE).is_none());
    }

    #[test]
    fn fifo_realizes_oldest_lots_first() {
        // Buy 10@100 then 10@110; sell 15@120 consumes 10@100 (+200) and
        // 5@110 (+50) = +250 realized, all short-term, all this year.
        let fills = vec![
            fill("AAA", "buy", 10.0, 100.0, "2026-02-01"),
            fill("AAA", "buy", 10.0, 110.0, "2026-03-01"),
            fill("AAA", "sell", 15.0, 120.0, "2026-04-01"),
        ];
        // 5 shares left @110, now worth 130 -> +100 unrealized.
        let positions = vec![position("AAA", 5.0, 130.0)];
        let tax = estimate_taxes(&fills, &positions, "2026-06-15", TEST_RATE).unwrap();
        assert!((tax.realized_short_term - 250.0).abs() < 1e-6);
        assert_eq!(tax.realized_long_term, 0.0);
        assert!((tax.unrealized_short_term - 100.0).abs() < 1e-6);
        assert!((tax.estimated_tax() - 87.5).abs() < 1e-6); // 250 * 0.35
        assert!(!tax.has_long_term());
    }

    #[test]
    fn long_term_lots_are_classified_separately() {
        // Bought in 2024, sold in 2026 -> long-term realized, excluded from the
        // short-term tax estimate.
        let fills = vec![
            fill("BBB", "buy", 10.0, 100.0, "2024-01-10"),
            fill("BBB", "sell", 10.0, 150.0, "2026-02-10"),
        ];
        let tax = estimate_taxes(&fills, &[], "2026-06-15", TEST_RATE).unwrap();
        assert_eq!(tax.realized_short_term, 0.0);
        assert!((tax.realized_long_term - 500.0).abs() < 1e-6);
        assert_eq!(tax.estimated_tax(), 0.0);
        assert!(tax.has_long_term());
    }

    #[test]
    fn a_sale_on_the_anniversary_is_short_term_even_across_a_leap_day() {
        // 2023-03-01 to 2024-03-01 is 366 days but exactly one year: short-term.
        let on_anniversary = vec![
            fill("AAA", "buy", 10.0, 100.0, "2023-03-01"),
            fill("AAA", "sell", 10.0, 150.0, "2024-03-01"),
        ];
        let tax = estimate_taxes(&on_anniversary, &[], "2024-06-15", TEST_RATE).unwrap();
        assert!((tax.realized_short_term - 500.0).abs() < 1e-6);
        assert_eq!(tax.realized_long_term, 0.0);
        // The day after is long-term.
        let day_after = vec![
            fill("AAA", "buy", 10.0, 100.0, "2023-03-01"),
            fill("AAA", "sell", 10.0, 150.0, "2024-03-02"),
        ];
        let tax = estimate_taxes(&day_after, &[], "2024-06-15", TEST_RATE).unwrap();
        assert_eq!(tax.realized_short_term, 0.0);
        assert!((tax.realized_long_term - 500.0).abs() < 1e-6);
        // Open lots use the same rule against today.
        let open = vec![fill("AAA", "buy", 10.0, 100.0, "2025-06-15")];
        let held = vec![position("AAA", 10.0, 110.0)];
        let tax = estimate_taxes(&open, &held, "2026-06-15", TEST_RATE).unwrap();
        assert!((tax.unrealized_short_term - 100.0).abs() < 1e-6);
        let tax = estimate_taxes(&open, &held, "2026-06-16", TEST_RATE).unwrap();
        assert!((tax.unrealized_long_term - 100.0).abs() < 1e-6);
    }

    #[test]
    fn fills_replay_in_the_order_given_and_symbols_may_interleave() {
        // Each symbol in execution order: buy, sell, short, then the cover.
        let fills = vec![
            fill("BBB", "buy", 1.0, 10.0, "2026-05-01"),
            fill("AAA", "buy", 10.0, 100.0, "2026-04-01"),
            fill("AAA", "sell", 10.0, 110.0, "2026-04-01"),
            fill("AAA", "sell_short", 5.0, 110.0, "2026-04-01"),
            fill("AAA", "buy", 5.0, 105.0, "2026-04-02"), // covers the short
        ];
        let positions = vec![position("AAA", 0.0, 130.0), position("BBB", 1.0, 12.0)];
        let tax = estimate_taxes(&fills, &positions, "2026-06-15", TEST_RATE).unwrap();
        assert!((tax.realized_short_term - 100.0).abs() < 1e-6); // 10 × 10
        assert!((tax.unrealized_short_term - 2.0).abs() < 1e-6); // BBB only
    }

    #[test]
    fn a_symbol_going_back_in_time_gives_no_estimate() {
        // Newest first: the reversed order would drop the sale silently.
        let fills = vec![
            fill("AAA", "sell", 10.0, 120.0, "2026-04-02"),
            fill("AAA", "buy", 10.0, 100.0, "2026-04-01"),
        ];
        assert!(estimate_taxes(&fills, &[], "2026-06-15", TEST_RATE).is_none());
    }

    #[test]
    fn reads_sides_in_any_case_and_skips_what_it_cannot_read() {
        let fills = vec![
            fill("AAA", "Buy", 10.0, 100.0, "2026-2-1"),
            fill("AAA", "SELL", 4.0, 110.0, "2026-03-01"),
            fill("AAA", "transfer", 99.0, 1.0, "2026-04-02"),
            fill("AAA", "buy", 99.0, 1.0, "2026-04-03T14:30:00Z"),
        ];
        let positions = vec![position("AAA", 6.0, 100.0)];
        let tax = estimate_taxes(&fills, &positions, "2026-06-15", TEST_RATE).unwrap();
        assert!((tax.realized_short_term - 40.0).abs() < 1e-6); // 4 × 10
        assert!(tax.unrealized_short_term.abs() < 1e-6); // 6 left at 100
                                                         // Fills given but none readable: no estimate, not a zero one.
        let unreadable = vec![fill("AAA", "buy", 10.0, 100.0, "2026-04-03T14:30:00Z")];
        assert!(estimate_taxes(&unreadable, &positions, "2026-06-15", TEST_RATE).is_none());
    }

    #[test]
    fn a_short_and_its_cover_leave_the_long_lots_alone() {
        let fills = vec![
            fill("AAA", "buy", 10.0, 50.0, "2026-01-05"),
            // Short 5 and cover them: neither touches the 10 @ 50 lot.
            fill("AAA", "sell_short", 5.0, 120.0, "2026-02-02"),
            fill("AAA", "buy", 5.0, 100.0, "2026-03-02"),
            // A buy beyond the short opens a lot for the rest only.
            fill("AAA", "sell_short", 3.0, 90.0, "2026-04-01"),
            fill("AAA", "buy", 8.0, 80.0, "2026-04-01"),
            fill("AAA", "sell", 12.0, 95.0, "2026-05-01"),
        ];
        let positions = vec![position("AAA", 3.0, 100.0)];
        let tax = estimate_taxes(&fills, &positions, "2026-06-15", TEST_RATE).unwrap();
        // Sells 10 @ 50 (+450) then 2 of the 5 @ 80 (+30).
        assert!((tax.realized_short_term - 480.0).abs() < 1e-6);
        // 3 @ 80 left, now at 100.
        assert!((tax.unrealized_short_term - 60.0).abs() < 1e-6);
    }

    #[test]
    fn total_tax_nets_a_loss_on_one_side_against_a_gain_on_the_other() {
        let at = |short: f64, long: f64| TaxEstimate {
            year: 2026,
            realized_short_term: short,
            realized_long_term: long,
            unrealized_short_term: 0.0,
            unrealized_long_term: 0.0,
            short_term_rate: TEST_RATE,
        };
        // A 500 long-term loss offsets short-term gains: 500 left, short-term.
        let t = at(1_000.0, -500.0);
        assert!((t.total_tax_if_liquidated(0.15) - 175.0).abs() < 1e-6);
        assert!((t.effective_rate(0.15) - 0.35).abs() < 1e-6);
        // A 1,000 short-term loss offsets long-term gains: 500 left, long-term.
        let t = at(-1_000.0, 1_500.0);
        assert!((t.total_tax_if_liquidated(0.15) - 75.0).abs() < 1e-6);
        assert!((t.effective_rate(0.15) - 0.15).abs() < 1e-6);
        // A net loss offsets ordinary income, so it's valued at the short-term
        // rate, whichever side it comes from.
        let t = at(1_000.0, -1_500.0);
        assert!((t.total_tax_if_liquidated(0.15) - -175.0).abs() < 1e-6);
        assert_eq!(t.effective_rate(0.15), 0.0);
        let t = at(-100.0, -100.0);
        assert!((t.total_tax_if_liquidated(0.15) - -70.0).abs() < 1e-6);
    }

    #[test]
    fn realized_gains_outside_the_tax_year_are_excluded() {
        // The sale happened last year, so it doesn't count toward this year.
        let fills = vec![
            fill("AAA", "buy", 10.0, 100.0, "2025-01-01"),
            fill("AAA", "sell", 10.0, 120.0, "2025-06-01"),
        ];
        let tax = estimate_taxes(&fills, &[], "2026-06-15", TEST_RATE).unwrap();
        assert_eq!(tax.realized_short_term, 0.0);
        assert_eq!(tax.realized_long_term, 0.0);
    }

    #[test]
    fn unrealized_values_open_lots_against_current_price() {
        let fills = vec![fill("SAFE", "buy", 100.0, 100.0, "2026-05-01")];
        let positions = vec![position("SAFE", 100.0, 100.5)];
        let tax = estimate_taxes(&fills, &positions, "2026-06-15", TEST_RATE).unwrap();
        assert_eq!(tax.realized_short_term, 0.0);
        assert!((tax.unrealized_short_term - 50.0).abs() < 1e-6); // (100.5-100)*100
        assert!((tax.tax_if_liquidated() - 17.5).abs() < 1e-6); // (0+50) * 0.35
    }

    #[test]
    fn effective_rate_blends_short_and_long_term() {
        // +100 short-term (realized) taxed at 0.35, +100 long-term (unrealized)
        // taxed at 0.15: total tax 50 on 200 of gains -> effective 25%.
        let fills = vec![
            fill("AAA", "buy", 10.0, 100.0, "2026-01-01"),
            fill("AAA", "sell", 10.0, 110.0, "2026-02-01"), // +100 short-term realized
            fill("BBB", "buy", 10.0, 100.0, "2024-01-01"),  // held >1yr, still open
        ];
        let positions = vec![position("BBB", 10.0, 110.0)]; // +100 long-term unrealized
        let tax = estimate_taxes(&fills, &positions, "2026-06-15", TEST_RATE).unwrap();
        assert!((tax.total_tax_if_liquidated(0.15) - 50.0).abs() < 1e-6); // 100*.35 + 100*.15
        assert!((tax.effective_rate(0.15) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn effective_rate_is_zero_on_a_net_loss() {
        let fills = vec![fill("AAA", "buy", 10.0, 100.0, "2026-01-01")];
        let positions = vec![position("AAA", 10.0, 80.0)]; // -200 unrealized
        let tax = estimate_taxes(&fills, &positions, "2026-06-15", TEST_RATE).unwrap();
        assert_eq!(tax.effective_rate(0.15), 0.0);
    }

    #[test]
    fn tax_if_liquidated_nets_unrealized_loss_against_realized_gain() {
        let fills = vec![
            fill("AAA", "buy", 10.0, 100.0, "2026-01-01"),
            fill("AAA", "sell", 10.0, 130.0, "2026-02-01"), // +300 realized
            fill("BBB", "buy", 10.0, 100.0, "2026-03-01"),  // still open
        ];
        let positions = vec![position("BBB", 10.0, 80.0)]; // -200 unrealized
        let tax = estimate_taxes(&fills, &positions, "2026-06-15", TEST_RATE).unwrap();
        assert!((tax.estimated_tax() - 105.0).abs() < 1e-6); // 300 * 0.35
                                                             // Liquidating harvests the -200 loss: (300 - 200) * 0.35 = 35, below 105.
        assert!((tax.tax_if_liquidated() - 35.0).abs() < 1e-6);
    }
}
