# Drover

Drover runs decision-tree trading strategies on a schedule, and its local backtester counts
taxes. A drover drives a herd to market; this one drives your strategies there.

- **Strategies as trees.** A strategy is a small decision tree over indicators (moving
  averages, RSI, drawdown) that picks the day's target weights.
- **Runs itself.** Scheduled AWS Lambdas rebalance at the close through the Alpaca API, snapshot
  equity during the day, and email a daily report.
- **Honest backtests.** The backtester replays the same code the live jobs run, and reports
  returns after estimated capital-gains tax, not just before.

> **Status:** being moved over from a private project one reviewed pull request at a time.
> Follow the [Migration milestone](https://github.com/soapdogg/drover/milestone/1) for progress. Not usable yet.

> **⚠️ This software is meant to place real trades with real money.** It is a personal project,
> not audited, and comes with no warranty (see [LICENSE](LICENSE)). Nothing here is financial or
> tax advice.
