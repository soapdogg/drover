//! Drover's trading domain: holdings, orders, indicators, and the strategy tree
//! that turns market data into target weights.
//!
//! Nothing in this crate performs I/O. The [`broker::Broker`] trait is the only
//! seam to the outside world: production code implements it over a broker's
//! REST API, and tests implement it with fakes.

pub mod allocation;
pub mod broker;
pub mod cash;
pub mod exposure;
pub mod guard;
pub mod indicators;
pub(crate) mod lookback;
pub mod model;
pub mod tax;
pub mod tree;
pub mod year_end;

pub use model::{
    Account, AggregateBar, BarsBySymbol, PortfolioAllocation, Position, TargetAllocation, CASH,
};
