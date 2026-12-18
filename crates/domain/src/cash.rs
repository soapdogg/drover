//! Telling money moved in or out of the account apart from gains and losses.
//!
//! The broker books deposits and withdrawals as activities, but not always when
//! the money moves: Alpaca takes a bank withdrawal out of cash the minute it is
//! requested and books the activity later. Counting booked activities alone
//! reads the request as a loss that day and the booking as a gain another day.
//!
//! So each daily snapshot keeps a [`CashMark`], and the next reading checks the
//! account's cash against it. Trades, fees, dividends and booked transfers
//! explain every change in cash; cash that left without any of them is a
//! withdrawal still waiting to be booked. It counts on the day it left, and its
//! booking, whenever that comes, changes nothing.

use serde::{Deserialize, Serialize};

/// Unexplained cash below this is noise: fees leave cash hours before they are
/// booked, usually a few dollars a day.
const NOISE: f64 = 100.0;

/// A withdrawal is asked for in round numbers, but the day's unbooked fees sit
/// on top of it. Within this much of a whole hundred, the hundred is taken; the
/// booking settles any difference.
const FEE_SLACK: f64 = 15.0;

/// What kind of change in cash a [`CashMovement`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CashKind {
    /// A deposit (positive) or withdrawal (negative).
    Transfer,
    /// A fill: a buy spends cash, a sale raises it.
    Trade,
    /// Charged to the account on its `day`, though booked hours later.
    Fee,
    /// Dividends, interest, and anything else the account was paid or charged.
    Other,
}

/// One booked change in the account's cash.
#[derive(Debug, Clone, PartialEq)]
pub struct CashMovement {
    /// What moved the cash.
    pub kind: CashKind,
    /// When it was booked (RFC 3339).
    pub booked_at: String,
    /// The day it belongs to (`YYYY-MM-DD`).
    pub day: String,
    /// Signed: positive adds cash.
    pub amount: f64,
}

/// The account's cash as a daily snapshot found it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CashMark {
    /// The account's cash, in dollars.
    pub cash: f64,
    /// Cash that has moved with no activity to explain it yet. Negative is a
    /// withdrawal waiting to be booked, and has been counted as one. Positive
    /// is not counted: it may be a dividend, and a deposit is counted once the
    /// broker books it.
    pub unbooked: f64,
    /// When `cash` was read (RFC 3339). The next reading starts here.
    pub at: String,
}

/// The money moved in or out since `prior`, and the unbooked cash to carry.
/// `transfers` and `other` are the booked movements since then: deposits less
/// withdrawals, and everything else.
pub fn reconcile(prior: &CashMark, cash: f64, transfers: f64, other: f64) -> (f64, f64) {
    let settle = |v: f64| {
        let whole = (v / 100.0).round() * 100.0;
        if v.abs() < NOISE {
            0.0
        } else if v < 0.0 && (v - whole).abs() < FEE_SLACK {
            whole
        } else {
            v
        }
    };
    let unbooked = settle(prior.unbooked + settle(cash - prior.cash - other - transfers));
    let counted = |v: f64| v.min(0.0);
    (
        transfers + counted(unbooked) - counted(prior.unbooked),
        unbooked,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mark(cash: f64, unbooked: f64) -> CashMark {
        CashMark {
            cash,
            unbooked,
            at: "2026-03-02T21:16:00Z".to_string(),
        }
    }

    #[test]
    fn a_withdrawal_counts_the_day_the_cash_leaves_and_not_again_when_booked() {
        // The cash is gone, nothing is booked.
        let (flow, unbooked) = reconcile(&mark(80_250.40, 0.0), 60_250.40, 0.0, 0.0);
        assert_eq!((flow, unbooked), (-20_000.0, -20_000.0));
        // A day passes with no booking.
        assert_eq!(
            reconcile(&mark(60_250.40, -20_000.0), 60_250.40, 0.0, 0.0),
            (0.0, -20_000.0)
        );
        // Booked: cash doesn't move, and neither does the total.
        assert_eq!(
            reconcile(&mark(60_250.40, -20_000.0), 60_250.40, -20_000.0, 0.0),
            (0.0, 0.0)
        );
    }

    #[test]
    fn a_wire_fee_is_a_cost_and_not_part_of_the_withdrawal() {
        // $20,000 asked for: $19,985 is sent and the broker keeps a $15 wire
        // fee. The cash leaves in the morning; both are booked that afternoon.
        let before = mark(80_250.40, 0.0);
        assert_eq!(
            reconcile(&before, 60_250.40, -19_985.0, -15.0),
            (-19_985.0, 0.0)
        );
        // Booked only after a snapshot had counted the whole $20,000, the fee
        // dated to the day already closed: the $15 is handed back as a cost.
        assert_eq!(
            reconcile(&mark(60_250.40, -20_000.0), 60_250.40, -19_985.0, 0.0),
            (15.0, 0.0)
        );
    }

    #[test]
    fn a_withdrawal_that_comes_back_is_money_in() {
        let (flow, unbooked) = reconcile(&mark(60_250.40, -20_000.0), 80_250.40, 0.0, 0.0);
        assert_eq!((flow, unbooked), (20_000.0, 0.0));
    }

    #[test]
    fn a_transfer_booked_as_it_moves_counts_once() {
        assert_eq!(
            reconcile(&mark(1_000.0, 0.0), 26_000.0, 25_000.0, 0.0),
            (25_000.0, 0.0)
        );
        assert_eq!(
            reconcile(&mark(30_000.0, 0.0), 10_000.0, -20_000.0, 0.0),
            (-20_000.0, 0.0)
        );
    }

    #[test]
    fn trades_and_unbooked_fees_are_not_withdrawals() {
        // $90k of buying, and $7 of fees not booked yet.
        assert_eq!(
            reconcile(&mark(100_000.0, 0.0), 9_993.0, 0.0, -90_000.0),
            (0.0, 0.0)
        );
        // The same day's withdrawal isn't muddied by the fees, and its booking
        // leaves nothing behind.
        let (flow, unbooked) = reconcile(&mark(100_000.0, 0.0), 4_993.0, 0.0, -90_000.0);
        assert_eq!((flow, unbooked), (-5_000.0, -5_000.0));
        assert_eq!(
            reconcile(&mark(4_993.0, unbooked), 4_993.0, -5_000.0, 0.0),
            (0.0, 0.0)
        );
    }

    #[test]
    fn cash_in_ahead_of_its_booking_is_carried_but_not_counted() {
        // A dividend paid before it is booked is not a deposit...
        let (flow, unbooked) = reconcile(&mark(1_000.0, 0.0), 1_334.56, 0.0, 0.0);
        assert_eq!(flow, 0.0);
        assert!((unbooked - 334.56).abs() < 1e-6);
        // ...and its booking is not a withdrawal.
        assert_eq!(
            reconcile(&mark(1_334.56, unbooked), 1_334.56, 0.0, 334.56),
            (0.0, 0.0)
        );
    }
}
