//! What a traded instrument is actually exposed to.
//!
//! Leveraged and inverse ETFs are opaque on their own: TQQQ generates almost no
//! news of its own, and reading headlines for the ticker tells you nothing. What
//! moves it is the Nasdaq-100. Worse, an inverse holding flips the sign — a
//! rally is bad news for SQQQ — so showing a bullish headline next to it without
//! saying so is actively misleading.
//!
//! This table maps each instrument to the unlevered, liquid ETF that tracks the
//! same exposure and *does* have coverage, plus a signed leverage factor and a
//! label to display.
//!
//! It is curated reference data, not something derivable from the broker:
//! Alpaca's asset metadata carries no leverage or underlying information. That
//! makes it a maintenance burden and a correctness risk — issuers do change
//! leverage ratios (several Direxion funds moved from 3x to 2x in 2020) and
//! close funds outright. An unknown symbol therefore resolves to `None` and the
//! caller shows nothing, which is the right failure: a missing exposure label is
//! a small gap, a wrong one is a lie about what you own.

/// A traded instrument's underlying exposure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Exposure {
    pub symbol: &'static str,
    /// Unlevered ETF tracking the same thing, used to look up news.
    ///
    /// `None` for cash-equivalents: a T-bill fund has no news worth showing,
    /// and the honest answer to "why am I holding this?" is "you're in cash".
    pub news_proxy: Option<&'static str>,
    /// Signed multiple of the underlying: `1.0` unlevered, `-3.0` for a 3x
    /// inverse fund.
    pub factor: f64,
    /// Display label, e.g. "3x Nasdaq-100".
    pub label: &'static str,
    /// A T-bill fund. Nothing to explain beyond "you're in cash".
    pub cash_equivalent: bool,
    /// A risk that isn't visible in the price and isn't implied by the label:
    /// ETN issuer credit, or the structural decay of a volatility product.
    pub note: Option<&'static str>,
}

impl Exposure {
    /// Moves opposite its underlying, so good news for the index is bad news
    /// for the holder.
    pub fn is_inverse(&self) -> bool {
        self.factor < 0.0
    }

    /// Moves more than its underlying, either way.
    pub fn is_levered(&self) -> bool {
        self.factor.abs() > 1.0
    }

    /// A T-bill fund: held as cash, with nothing else to explain.
    pub fn is_cash_equivalent(&self) -> bool {
        self.cash_equivalent
    }
}

/// The exposure a symbol carries, or `None` when it isn't in the table.
///
/// [`crate::CASH`], the tree's symbol for uninvested cash, has no row, so it
/// is `None` too: a caller that sorts holdings into cash and market exposure
/// has to check for it separately.
pub fn exposure_of(symbol: &str) -> Option<&'static Exposure> {
    EXPOSURES
        .iter()
        .find(|e| e.symbol.eq_ignore_ascii_case(symbol))
}

/// Distinct tickers to pull news for, given a set of held symbols.
///
/// Deduplicated, because a portfolio holding both QQQ and TQQQ wants one set of
/// Nasdaq-100 headlines rather than two.
///
/// An unmapped symbol falls back to itself, since an ordinary ETF or stock is
/// its own best subject. That is not safe for a geared or inverse fund missing
/// from the table: it gets headlines about its own ticker with no inverse
/// warning, so the table has to list every geared fund a strategy holds.
/// [`crate::CASH`] falls back the same way and is sent as a ticker; callers
/// leave it out. Mapped entries with no proxy (cash and the volatility
/// products) are skipped outright.
pub fn news_proxies_for<'a>(symbols: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut proxies: Vec<String> = Vec::new();
    for symbol in symbols {
        let proxy = match exposure_of(symbol) {
            Some(exposure) => match exposure.news_proxy {
                Some(proxy) => proxy.to_string(),
                None => continue,
            },
            None => symbol.to_string(),
        };
        if !proxies.iter().any(|p| p.eq_ignore_ascii_case(&proxy)) {
            proxies.push(proxy);
        }
    }
    proxies
}

/// A geared or unlevered fund whose news lives under `news_proxy`.
const fn e(
    symbol: &'static str,
    news_proxy: &'static str,
    factor: f64,
    label: &'static str,
) -> Exposure {
    Exposure {
        symbol,
        news_proxy: Some(news_proxy),
        factor,
        label,
        cash_equivalent: false,
        note: None,
    }
}

/// A T-bill fund: no proxy, no news.
const fn cash(symbol: &'static str, label: &'static str) -> Exposure {
    Exposure {
        symbol,
        news_proxy: None,
        factor: 1.0,
        label,
        cash_equivalent: true,
        note: None,
    }
}

/// Anything carrying a risk the label alone doesn't convey. `news_proxy` is
/// `None` where no single ticker honestly covers the exposure.
const fn noted(
    symbol: &'static str,
    news_proxy: Option<&'static str>,
    factor: f64,
    label: &'static str,
    note: &'static str,
) -> Exposure {
    Exposure {
        symbol,
        news_proxy,
        factor,
        label,
        cash_equivalent: false,
        note: Some(note),
    }
}

/// Curated instrument -> exposure table, verified against issuer fact sheets
/// and SEC filings.
///
/// Check the prospectus before adding or changing a row. A wrong leverage
/// factor here misstates the risk of a position, and stale data is common:
/// Direxion cut NUGT, DUST, JNUG, JDST, ERX and ERY from 3x to 2x after the
/// close on 2020-03-31, and most third-party sources still say 3x. Equally,
/// resist "correcting" SOXL and LABU down — both have been 3x continuously.
pub static EXPOSURES: &[Exposure] = &[
    // --- Cash equivalents: no issuer news exists; only front-end rates move them. ---
    cash("SGOV", "Cash · 0-3mo T-bills"),
    cash("BIL", "Cash · 1-3mo T-bills"),
    cash("SHV", "Cash · 0-1yr Treasuries"),
    // Box-spread ETF: tracks ~T-bill returns but accrues as capital gains rather
    // than ordinary-income dividends, which can make it a tax-efficient way to
    // hold cash. Same cash exposure as the bill funds above for allocation and
    // leverage purposes.
    cash("BOXX", "Cash · box-spread"),
    // --- Nasdaq-100 ---
    e("QQQ", "QQQ", 1.0, "Nasdaq-100"),
    e("TQQQ", "QQQ", 3.0, "3x Nasdaq-100"),
    e("SQQQ", "QQQ", -3.0, "-3x Nasdaq-100"),
    e("QLD", "QQQ", 2.0, "2x Nasdaq-100"),
    e("QID", "QQQ", -2.0, "-2x Nasdaq-100"),
    // --- S&P 500 ---
    e("SPY", "SPY", 1.0, "S&P 500"),
    e("UPRO", "SPY", 3.0, "3x S&P 500"),
    e("SPXL", "SPY", 3.0, "3x S&P 500"),
    e("SPXS", "SPY", -3.0, "-3x S&P 500"),
    e("SPXU", "SPY", -3.0, "-3x S&P 500"),
    e("SSO", "SPY", 2.0, "2x S&P 500"),
    e("SDS", "SPY", -2.0, "-2x S&P 500"),
    // --- Dow / small cap ---
    e("DIA", "DIA", 1.0, "Dow 30"),
    e("UDOW", "DIA", 3.0, "3x Dow 30"),
    e("SDOW", "DIA", -3.0, "-3x Dow 30"),
    e("IWM", "IWM", 1.0, "Russell 2000"),
    e("TNA", "IWM", 3.0, "3x Small Cap"),
    e("TZA", "IWM", -3.0, "-3x Small Cap"),
    // --- Gold miners. GDXU/GDXD track a basket of GDX + GDXJ, so GDX is an
    //     unusually exact proxy. NUGT/DUST are 2x, not the widely-quoted 3x. ---
    e("GDX", "GDX", 1.0, "Gold Miners"),
    e("GDXJ", "GDXJ", 1.0, "Junior Gold Miners"),
    noted(
        "GDXU",
        Some("GDX"),
        3.0,
        "3x Gold Miners",
        "ETN — an unsecured BMO obligation, not fund NAV",
    ),
    noted(
        "GDXD",
        Some("GDX"),
        -3.0,
        "-3x Gold Miners",
        "ETN — an unsecured BMO obligation, not fund NAV",
    ),
    e("NUGT", "GDX", 2.0, "2x Gold Miners"),
    e("DUST", "GDX", -2.0, "-2x Gold Miners"),
    e("JNUG", "GDXJ", 2.0, "2x Junior Gold Miners"),
    e("JDST", "GDXJ", -2.0, "-2x Junior Gold Miners"),
    // --- Volatility. These track VIX *futures*, not the VIX spot index and not
    //     any equity index, so no single ticker honestly covers them. ---
    noted(
        "VXX",
        None,
        1.0,
        "Long VIX short-term futures",
        "ETN; rises when equities fall, and decays structurally in calm markets",
    ),
    noted(
        "UVXY",
        None,
        1.5,
        "1.5x VIX short-term futures",
        "Rises when equities fall, and decays structurally in calm markets",
    ),
    noted(
        "SVXY",
        None,
        -0.5,
        "-0.5x VIX short-term futures",
        "Short volatility: gains slowly, loses violently when equities fall",
    ),
    // --- Sectors. SOXL/SOXS moved to the NYSE Semiconductor Index in 2021,
    //     which SOXX tracks exactly — SMH is a different index. ---
    e("SOXX", "SOXX", 1.0, "Semiconductors"),
    e("SOXL", "SOXX", 3.0, "3x Semiconductors"),
    e("SOXS", "SOXX", -3.0, "-3x Semiconductors"),
    e("XBI", "XBI", 1.0, "Biotech"),
    e("LABU", "XBI", 3.0, "3x Biotech"),
    e("LABD", "XBI", -3.0, "-3x Biotech"),
    e("XLF", "XLF", 1.0, "Financials"),
    e("FAS", "XLF", 3.0, "3x Financials"),
    e("FAZ", "XLF", -3.0, "-3x Financials"),
    e("XLE", "XLE", 1.0, "Energy"),
    e("ERX", "XLE", 2.0, "2x Energy"),
    e("ERY", "XLE", -2.0, "-2x Energy"),
    // --- Rates ---
    e("TLT", "TLT", 1.0, "20+yr Treasuries"),
    e("TMF", "TLT", 3.0, "3x Long Treasuries"),
    e("TMV", "TLT", -3.0, "-3x Long Treasuries"),
    // --- China ---
    e("FXI", "FXI", 1.0, "China Large-Cap"),
    e("YINN", "FXI", 3.0, "3x China Large-Cap"),
    e("YANG", "FXI", -3.0, "-3x China Large-Cap"),
    // --- Commodities ---
    e("UNG", "UNG", 1.0, "Natural Gas"),
    e("BOIL", "UNG", 2.0, "2x Natural Gas"),
    e("KOLD", "UNG", -2.0, "-2x Natural Gas"),
    e("USO", "USO", 1.0, "WTI Crude"),
    e("UCO", "USO", 2.0, "2x WTI Crude"),
    e("SCO", "USO", -2.0, "-2x WTI Crude"),
    e("SLV", "SLV", 1.0, "Silver"),
    e("AGQ", "SLV", 2.0, "2x Silver"),
    e("ZSL", "SLV", -2.0, "-2x Silver"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_is_case_insensitive() {
        assert_eq!(exposure_of("sgov").map(|e| e.symbol), Some("SGOV"));
        assert_eq!(exposure_of("SGOV").map(|e| e.symbol), Some("SGOV"));
    }

    #[test]
    fn unknown_symbol_has_no_exposure() {
        // Silence beats a guess: an unmapped ticker shows no label at all
        // rather than an invented one.
        assert!(exposure_of("NOTATICKER").is_none());
    }

    #[test]
    fn cash_equivalents_have_no_news_proxy() {
        let sgov = exposure_of("SGOV").unwrap();
        assert!(sgov.is_cash_equivalent());
        assert!(!sgov.is_levered());
        assert!(!sgov.is_inverse());
    }

    #[test]
    fn news_proxies_resolve_through_to_the_underlying() {
        // The whole point: TQQQ's news is QQQ's news.
        assert_eq!(news_proxies_for(["TQQQ"]), vec!["QQQ"]);
    }

    #[test]
    fn news_proxies_deduplicate_across_a_shared_underlying() {
        // Holding the index and a geared version of it is one subject.
        assert_eq!(news_proxies_for(["QQQ", "TQQQ", "SQQQ"]), vec!["QQQ"]);
    }

    #[test]
    fn news_proxies_skip_cash_and_volatility() {
        // Cash has no issuer news; VIX futures have no honest single-ticker
        // proxy. Both are better as silence than as something approximate.
        assert!(news_proxies_for(["SGOV", "BIL", "VXX", "UVXY"]).is_empty());
    }

    #[test]
    fn unmapped_symbols_fall_back_to_themselves() {
        // An ordinary ticker is its own best subject.
        assert_eq!(news_proxies_for(["AAPL"]), vec!["AAPL"]);
    }

    // --- regression guards on facts that stale sources get wrong ---

    #[test]
    fn direxion_two_times_funds_are_not_three_times() {
        // Cut from 3x to 2x after the close on 2020-03-31. Most third-party
        // data still says 3x.
        for symbol in ["NUGT", "DUST", "JNUG", "JDST", "ERX", "ERY"] {
            let factor = exposure_of(symbol).unwrap().factor.abs();
            assert_eq!(factor, 2.0, "{symbol} should be 2x, not {factor}x");
        }
    }

    #[test]
    fn soxl_and_labu_are_still_three_times() {
        // The counterpart trap: these were never cut, so don't "fix" them down.
        assert_eq!(exposure_of("SOXL").unwrap().factor, 3.0);
        assert_eq!(exposure_of("LABU").unwrap().factor, 3.0);
    }

    #[test]
    fn semiconductor_funds_proxy_to_soxx_not_smh() {
        // SOXL/SOXS moved to the NYSE Semiconductor Index, which SOXX tracks
        // exactly; SMH tracks a different index.
        assert_eq!(exposure_of("SOXL").unwrap().news_proxy, Some("SOXX"));
        assert_eq!(exposure_of("SOXS").unwrap().news_proxy, Some("SOXX"));
    }

    #[test]
    fn gold_miner_etns_are_three_times_and_flag_credit_risk() {
        for symbol in ["GDXU", "GDXD"] {
            let exposure = exposure_of(symbol).unwrap();
            assert_eq!(exposure.factor.abs(), 3.0);
            assert_eq!(exposure.news_proxy, Some("GDX"));
            // These are unsecured bank obligations, not funds.
            assert!(exposure.note.unwrap().contains("ETN"));
        }
    }

    #[test]
    fn volatility_products_carry_their_real_factors() {
        // UVXY dropped 2x -> 1.5x and SVXY -1x -> -0.5x after 2018-02-27;
        // VXX is unlevered despite sitting in the same family.
        assert_eq!(exposure_of("VXX").unwrap().factor, 1.0);
        assert_eq!(exposure_of("UVXY").unwrap().factor, 1.5);
        assert_eq!(exposure_of("SVXY").unwrap().factor, -0.5);
        for symbol in ["VXX", "UVXY", "SVXY"] {
            assert!(exposure_of(symbol).unwrap().note.is_some());
        }
    }

    #[test]
    fn inverse_funds_are_flagged() {
        assert!(exposure_of("SQQQ").unwrap().is_inverse());
        assert!(exposure_of("SVXY").unwrap().is_inverse());
        assert!(!exposure_of("TQQQ").unwrap().is_inverse());
    }

    #[test]
    fn every_proxy_is_itself_in_the_table() {
        // A proxy that isn't mapped would have no label of its own, and would
        // silently drop out of any exposure-driven display.
        for exposure in EXPOSURES {
            if let Some(proxy) = exposure.news_proxy {
                assert!(
                    exposure_of(proxy).is_some(),
                    "{} points at unmapped proxy {proxy}",
                    exposure.symbol
                );
            }
        }
    }

    #[test]
    fn unlevered_proxies_are_self_referential() {
        // Every proxy ticker should be a 1x entry pointing at itself, or the
        // chain would need following more than one hop.
        for exposure in EXPOSURES {
            if let Some(proxy) = exposure.news_proxy {
                let target = exposure_of(proxy).unwrap();
                assert_eq!(target.news_proxy, Some(proxy), "{proxy} is not a root");
                assert_eq!(target.factor, 1.0, "{proxy} is a geared proxy");
            }
        }
    }

    #[test]
    fn table_has_no_duplicate_symbols() {
        let mut seen: Vec<&str> = Vec::new();
        for exposure in EXPOSURES {
            assert!(
                !seen.iter().any(|s| s.eq_ignore_ascii_case(exposure.symbol)),
                "duplicate entry for {}",
                exposure.symbol
            );
            seen.push(exposure.symbol);
        }
    }

    #[test]
    fn a_levered_fund_without_a_proxy_must_say_why() {
        // Showing no news for a geared position is fine only when the omission
        // is a decision — the VIX futures products have no honest single-ticker
        // proxy, and their note says so. What this rules out is a row where the
        // proxy was simply forgotten.
        for exposure in EXPOSURES.iter().filter(|e| e.is_levered()) {
            assert!(
                exposure.news_proxy.is_some() || exposure.note.is_some(),
                "{} is levered with neither a news proxy nor a note explaining why",
                exposure.symbol
            );
        }
    }

    #[test]
    fn a_fund_is_never_its_own_news_proxy() {
        // The whole point is to look past the ticker to something covered.
        for exposure in EXPOSURES.iter().filter(|e| e.is_levered()) {
            assert_ne!(exposure.news_proxy, Some(exposure.symbol));
        }
    }
}
