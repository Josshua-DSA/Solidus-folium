#!/usr/bin/env python3
"""
Parallel sharded Eulerpool harvester running disjoint SQLite checkpoints and raw directories.

Shards:
  - macro_etf_fx                   : Global/ID ETF flows & holdings, hourly FX/metals/oil/CFDs since 2015, Top 200 crypto, FRED/IMF/ECB/Eurostat/WorldBank, 27 futures curves, shipping, 30-country yields & macro
  - idx_rest_sp500_exited_g1       : Remaining IDX stocks + 779 historical exited S&P 500 + Global Top 1..7,000 + Transcripts & NLP
  - global_g2                      : Global equities 7,001..22,000 (15,000 companies, 18 historical endpoints)
  - global_g3                      : Global equities 22,001..end (~22,012 companies, 18 historical endpoints)
  - news_msci_energy_crypto_trends : ECB EUR/IDR FX, MSCI indexes, BIS, coal/energy, news sentiment/headlines, Google Trends, crypto 200..2000, US/IDX extras & extra-endpoint tail drain
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import pathlib
import sys
import urllib.parse
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.harvest_eulerpool import (  # noqa: E402
    CheckpointStore,
    EulerpoolClient,
    FUTURES_PRODUCTS,
    GENERAL_EQUITY_ENDPOINTS,
    GLOBAL_REST_ENDPOINTS,
    GLOBAL_TOP5000_ENDPOINTS,
    IDX_ONLY_ENDPOINTS,
    OUT_ROOT,
    RAW_ROOT,
    UNIVERSE_ROOT,
    _run_company_batch,
    load_api_key,
    safe_name,
)

SHARD_CHECKPOINT_DIR = OUT_ROOT / "checkpoints"

CORE_ETFS = [
    "EIDO", "IDX", "EEM", "VWO", "SPY", "IVV", "QQQ", "IWM", "DIA", "TLT",
    "IEF", "SHY", "HYG", "LQD", "GLD", "SLV", "GDX", "USO", "UNG", "COPX",
    "REMX", "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLU", "XLY", "XLB",
    "XLC", "XLRE", "SMH", "SOXX", "ARKK", "EWJ", "FXI", "MCHI", "INDA", "EWY",
    "EWT", "EWS", "EWM", "THD", "EPHE", "VNM", "EWZ", "EWA", "EWG", "EWU",
    "VGK", "FEZ", "KWEB", "BITO", "IBIT",
]
HOLDINGS_ETFS = set(CORE_ETFS[:20])

HOURLY_FX_SYMBOLS = [
    "EURUSD", "USDJPY", "GBPUSD", "AUDUSD", "USDCNH", "USDSGD",
    "XAUUSD", "XAGUSD", "USOIL", "UKOIL", "NATGAS", "COPPER",
    "US500", "US100", "US30", "BTCUSD", "ETHUSD",
]

YIELD_COUNTRIES = [
    "ID", "US", "JP", "CN", "DE", "GB", "SG", "IN", "AU", "KR",
    "MY", "TH", "VN", "PH", "BR", "FR", "IT", "ES", "CA", "CH",
    "NL", "SE", "NO", "MX", "ZA", "TR", "PL", "TW", "HK", "NZ",
]

WORLDBANK_COUNTRIES = [
    "IDN", "USA", "CHN", "JPN", "SGP", "IND", "MYS", "THA",
    "VNM", "PHL", "DEU", "GBR", "KOR", "AUS", "BRA",
]

MACRO_EXTRA_COUNTRIES = [
    "CN", "JP", "SG", "IN", "DE", "GB", "AU", "KR", "MY", "TH",
    "VN", "PH", "BR", "FR", "CA", "MX", "TW", "HK", "SA", "TR",
]

GLOBAL_G2_G3_ENDPOINTS: list[tuple[str, str]] = [
    ("candles", "/api/1/equity/candles/{symbol}?range=max"),
    ("overview", "/api/1/equity/overview/{symbol}"),
    ("fundamentals_q", "/api/1/equity/fundamentals-quarterly/{symbol}"),
    ("income_q", "/api/1/equity/income-statement-quarterly/{symbol}"),
    ("income_annual", "/api/1/equity/incomestatement/{symbol}"),
    ("balance_q", "/api/1/equity/balance-sheet-quarterly/{symbol}"),
    ("balance_annual", "/api/1/equity/balancesheet/{symbol}"),
    ("cashflow_q", "/api/1/equity/cashflow-statement-quarterly/{symbol}"),
    ("cashflow_annual", "/api/1/equity/cashflowstatement/{symbol}"),
    ("valuation_history", "/api/1/equity/valuation-history/{symbol}"),
    ("dividends", "/api/1/equity/dividends/{symbol}"),
    ("splits", "/api/1/equity/splits/{symbol}"),
    ("shares_outstanding", "/api/1/equity/shares-outstanding/{symbol}"),
    ("metrics", "/api/1/equity/metrics/{symbol}"),
    ("kpi", "/api/1/equity/kpi/{symbol}"),
    ("aaqs", "/api/1/equity/aaqs/{symbol}"),
    ("risk_exposure", "/api/1/risk-models/exposure/{symbol}"),
    ("earnings_cal", "/api/1/calendar/earnings-by-symbol/{symbol}"),
]


def _load_global_targets() -> list[tuple[str, str]]:
    idx500_f = UNIVERSE_ROOT / "indonesia_top500.json"
    idx_all_f = UNIVERSE_ROOT / "indonesia_all_candidates.json"
    us_f = UNIVERSE_ROOT / "us_sp500_and_ipo.json"
    sp_ex_f = UNIVERSE_ROOT / "sp500_historical_exited.json"
    global_f = UNIVERSE_ROOT / "global_equity_list.json"

    idx500 = json.loads(idx500_f.read_text()) if idx500_f.exists() else []
    idx_all = json.loads(idx_all_f.read_text()) if idx_all_f.exists() else []
    us_rows = json.loads(us_f.read_text()) if us_f.exists() else []
    sp_ex = json.loads(sp_ex_f.read_text()) if sp_ex_f.exists() else []
    global_stocks = json.loads(global_f.read_text()) if global_f.exists() else []

    done_tickers = {r["ticker"] for r in idx500 + us_rows + idx_all} | {r["symbol"] for r in sp_ex if r.get("symbol")}
    done_isins = {r["isin"] for r in idx500 + us_rows + idx_all if r.get("isin")}

    targets: list[tuple[str, str]] = []
    seen: set[str] = set()
    for row in global_stocks:
        if not isinstance(row, dict):
            continue
        isin = str(row.get("isin") or "").strip().upper()
        ticker = str(row.get("ticker") or "").strip().upper()
        ident = isin or ticker
        if not ident or ident in seen or isin in done_isins or ticker in done_tickers:
            continue
        seen.add(ident)
        targets.append((ident, ticker or ident))
    return targets


async def run_shard_macro_etf_fx(client: EulerpoolClient) -> None:
    sroot = RAW_ROOT / "shard_macro_etf_fx"
    print("[shard:macro_etf_fx] Starting ETFs, hourly FX/CFD, Crypto Top 200, FRED/IMF/ECB/Eurostat/WorldBank, Futures & Yields...", flush=True)

    # 1. Core & Indonesia ETFs
    etf_coros = []
    for t in CORE_ETFS:
        etf_coros.extend([
            client.fetch_and_save(
                task_key=f"s1:etf_candles:{t}", tier="s1_etf", category="etf_candles", symbol=t,
                endpoint=f"/api/1/equity/candles/{t}?range=max",
                out_path=sroot / "etf_candles" / f"{t}.json.gz",
            ),
            client.fetch_and_save(
                task_key=f"s1:etf_flows_d:{t}", tier="s1_etf", category="etf_flows_daily", symbol=t,
                endpoint=f"/api/1/etf/flows/{t}/daily?limit=20000",
                out_path=sroot / "etf_flows_daily" / f"{t}.json.gz",
            ),
            client.fetch_and_save(
                task_key=f"s1:etf_flows_m:{t}", tier="s1_etf", category="etf_flows_monthly", symbol=t,
                endpoint=f"/api/1/etf/flows/{t}/monthly?limit=5000",
                out_path=sroot / "etf_flows_monthly" / f"{t}.json.gz",
            ),
            client.fetch_and_save(
                task_key=f"s1:etf_countries:{t}", tier="s1_etf", category="etf_countries", symbol=t,
                endpoint=f"/api/1/etf/countries/{t}",
                out_path=sroot / "etf_countries" / f"{t}.json.gz",
            ),
        ])
        if t in HOLDINGS_ETFS:
            etf_coros.append(
                client.fetch_and_save(
                    task_key=f"s1:etf_holdings:{t}", tier="s1_etf", category="etf_holdings", symbol=t,
                    endpoint=f"/api/1/etf/holdings-history/{t}?limit=50000",
                    out_path=sroot / "etf_holdings" / f"{t}.json.gz",
                )
            )
    await asyncio.gather(*etf_coros)

    # 2. Hourly FX, Metals, Oil, Index CFDs & Crypto since 2015
    if not client.stop_requested:
        print(f"[shard:macro_etf_fx] Fetching hourly bars since 2015 for {len(HOURLY_FX_SYMBOLS)} symbols...", flush=True)
        for sym in HOURLY_FX_SYMBOLS:
            if client.stop_requested:
                break
            for p in range(6):
                page = await client.fetch_and_save(
                    task_key=f"s1:fx_hourly:{sym}:p{p}", tier="s1_fx_hourly", category="fx_hourly", symbol=f"{sym}_p{p}",
                    endpoint=f"/api/1/market/fx/hourly-bars?symbol={sym}&limit=20000&offset={p * 20000}",
                    out_path=sroot / "fx_hourly" / f"{sym}_p{p:02d}.json.gz",
                )
                if not isinstance(page, list) or len(page) < 20000 or client.stop_requested:
                    break

    # 3. Crypto Top 200
    if not client.stop_requested:
        clist = await client.fetch_and_save(
            task_key="s1:crypto_list:0_200", tier="s1_crypto", category="crypto_list", symbol="0_200",
            endpoint="/api/1/crypto/list/0/200",
            out_path=sroot / "crypto_list" / "0_200.json.gz",
        )
        c_syms: list[str] = []
        if isinstance(clist, list):
            for x in clist:
                if isinstance(x, dict):
                    s = str(x.get("symbol") or x.get("id") or "").strip()
                    if s:
                        c_syms.append(s)
                elif isinstance(x, str):
                    c_syms.append(x)
        elif isinstance(clist, dict):
            for x in clist.get("results", clist.get("data", [])):
                if isinstance(x, dict):
                    s = str(x.get("symbol") or x.get("id") or "").strip()
                    if s:
                        c_syms.append(s)
        if c_syms:
            print(f"[shard:macro_etf_fx] Fetching Crypto Top {len(c_syms)} profiles & historical quotes...", flush=True)
            c_coros = []
            for s in c_syms[:200]:
                q_s = urllib.parse.quote(s, safe="")
                c_coros.append(
                    client.fetch_and_save(
                        task_key=f"s1:crypto_prof:{s}", tier="s1_crypto", category="crypto_profile", symbol=s,
                        endpoint=f"/api/1/crypto/profile/{q_s}",
                        out_path=sroot / "crypto_profile" / f"{safe_name(s)}.json.gz",
                    )
                )
                c_coros.append(
                    client.fetch_and_save(
                        task_key=f"s1:crypto_quotes:{s}", tier="s1_crypto", category="crypto_quotes", symbol=s,
                        endpoint=f"/api/1/crypto/quotes/{q_s}?startdate=1420070400000",
                        out_path=sroot / "crypto_quotes" / f"{safe_name(s)}.json.gz",
                    )
                )
            for i in range(0, len(c_coros), 40):
                await asyncio.gather(*c_coros[i : i + 40])
                if client.stop_requested:
                    break

    # 4. Futures Curves + Shipping + Extra Gov Yields + Deep Macro Catalogs
    if not client.stop_requested:
        cat_eps = [
            ("fred_series", "ALL", "/api/1/macro/fred/series"),
            ("imf_series", "ALL", "/api/1/macro/imf/series"),
            ("ecb_series", "ALL", "/api/1/macro/ecb/series"),
            ("eurostat_series", "ALL", "/api/1/macro/eurostat/series"),
            ("macro_oecd", "ALL", "/api/1/macro/oecd"),
            ("macro_nat_stats", "ALL", "/api/1/macro/national-statistics"),
            ("macro_breakeven", "ALL", "/api/1/macro/breakeven-inflation"),
            ("macro_credit_cond", "ALL", "/api/1/macro/credit-conditions"),
            ("macro_funding_mkt", "ALL", "/api/1/macro/funding-markets"),
            ("shipping_indexes", "ALL", "/api/1/shipping/freight-indexes"),
            ("shipping_chokepoints", "ALL", "/api/1/shipping/chokepoints"),
        ]
        coros = [
            client.fetch_and_save(
                task_key=f"s1:{cat}:{sym}", tier="s1_macro", category=cat, symbol=sym,
                endpoint=ep, out_path=sroot / cat / f"{sym}.json.gz",
            )
            for cat, sym, ep in cat_eps
        ]
        for prod in FUTURES_PRODUCTS:
            coros.append(
                client.fetch_and_save(
                    task_key=f"s1:fcurve:{prod}", tier="s1_futures", category="futures_curve", symbol=prod,
                    endpoint=f"/api/1/commodity/futures-curve/{prod}",
                    out_path=sroot / "futures_curve" / f"{prod}.json.gz",
                )
            )
            coros.append(
                client.fetch_and_save(
                    task_key=f"s1:fcurve_hist:{prod}", tier="s1_futures", category="futures_curve_hist", symbol=prod,
                    endpoint=f"/api/1/commodity/futures-curve/{prod}/history?days=3650",
                    out_path=sroot / "futures_curve_hist" / f"{prod}.json.gz",
                )
            )
        for yc in YIELD_COUNTRIES:
            coros.append(
                client.fetch_and_save(
                    task_key=f"s1:gov_yields:{yc}", tier="s1_bonds", category="gov_yields", symbol=yc,
                    endpoint=f"/api/1/bonds/government-yields?country={yc}&limit=20000",
                    out_path=sroot / "gov_yields" / f"{yc}.json.gz",
                )
            )
        for wb_c in WORLDBANK_COUNTRIES:
            coros.append(
                client.fetch_and_save(
                    task_key=f"s1:wb_series:{wb_c}", tier="s1_wb", category="worldbank_series", symbol=wb_c,
                    endpoint=f"/api/1/macro/worldbank/series?country={wb_c}",
                    out_path=sroot / "worldbank_series" / f"{wb_c}.json.gz",
                )
            )
        for p in range(10):
            coros.append(
                client.fetch_and_save(
                    task_key=f"s1:shipping_rates:p{p}", tier="s1_ship", category="shipping_rates", symbol=f"p{p}",
                    endpoint=f"/api/1/shipping/freight-rates?limit=20000&offset={p * 20000}",
                    out_path=sroot / "shipping_rates" / f"page_{p:03d}.json.gz",
                )
            )
        await asyncio.gather(*coros)

        # Fetch FRED, IMF, ECB, Eurostat observations
        for cat_dir, obs_cat, ep_tmpl, key_field, max_n in (
            ("fred_series", "fred_obs", "/api/1/macro/fred/observations/{k}?limit=5000", "series_id", 5000),
            ("imf_series", "imf_obs", "/api/1/macro/imf/observations/{k}?limit=5000", "series_id", 4000),
            ("ecb_series", "ecb_obs", "/api/1/macro/ecb/observations/{k}?limit=5000", "series_key", 2500),
            ("eurostat_series", "eurostat_obs", "/api/1/macro/eurostat/observations/{k}?limit=5000", "series_id", 1500),
        ):
            cat_p = sroot / cat_dir / "ALL.json.gz"
            if cat_p.exists() and not client.stop_requested:
                items = json.loads(gzip.decompress(cat_p.read_bytes()).decode("utf-8"))
                if isinstance(items, list):
                    ids = [str(x.get(key_field) or x.get("id")) for x in items if isinstance(x, dict) and (x.get(key_field) or x.get("id"))][:max_n]
                    print(f"[shard:macro_etf_fx] Fetching {len(ids)} {obs_cat} series...", flush=True)
                    for i in range(0, len(ids), 40):
                        await asyncio.gather(
                            *(
                                client.fetch_and_save(
                                    task_key=f"s1:{obs_cat}:{sid}", tier="s1_macro", category=obs_cat, symbol=sid,
                                    endpoint=ep_tmpl.format(k=urllib.parse.quote(sid, safe="")),
                                    out_path=sroot / obs_cat / f"{safe_name(sid)}.json.gz",
                                )
                                for sid in ids[i : i + 40]
                            )
                        )
                        if client.stop_requested:
                            break

        # WorldBank observations
        wb_ids: list[str] = []
        wb_dir = sroot / "worldbank_series"
        if wb_dir.exists() and not client.stop_requested:
            for gf in sorted(wb_dir.glob("*.json.gz")):
                try:
                    items = json.loads(gzip.decompress(gf.read_bytes()).decode("utf-8"))
                    if isinstance(items, list):
                        for x in items:
                            if isinstance(x, dict) and (x.get("series_id") or x.get("id")):
                                wb_ids.append(str(x.get("series_id") or x.get("id")))
                except Exception:
                    continue
            wb_ids = list(dict.fromkeys(wb_ids))[:3000]
            print(f"[shard:macro_etf_fx] Fetching {len(wb_ids)} World Bank series...", flush=True)
            for i in range(0, len(wb_ids), 40):
                await asyncio.gather(
                    *(
                        client.fetch_and_save(
                            task_key=f"s1:wb_obs:{sid}", tier="s1_wb", category="worldbank_obs", symbol=sid,
                            endpoint=f"/api/1/macro/worldbank/observations/{urllib.parse.quote(sid, safe='')}?limit=5000",
                            out_path=sroot / "worldbank_obs" / f"{safe_name(sid)}.json.gz",
                        )
                        for sid in wb_ids[i : i + 40]
                    )
                )
                if client.stop_requested:
                    break

        # G20 / ASEAN country macro profiles & individual indicator series
        for cc in MACRO_EXTRA_COUNTRIES:
            if client.stop_requested:
                break
            c_data = await client.fetch_and_save(
                task_key=f"s1:country:{cc}", tier="s1_macro", category="macro_countries_extra", symbol=cc,
                endpoint=f"/api/1/macro/country/{cc}",
                out_path=sroot / "macro_countries_extra" / f"{cc}.json.gz",
            )
            if isinstance(c_data, dict):
                inds = c_data.get("indicators", [])
                ind_coros = []
                for ind in inds:
                    if not isinstance(ind, dict):
                        continue
                    slug_raw = str(ind.get("slug") or ind.get("url") or "").strip("/")
                    if not slug_raw:
                        continue
                    parts = slug_raw.split("/")
                    c_part, i_slug = (parts[0], parts[-1]) if len(parts) >= 2 else (cc.lower(), parts[0])
                    ind_coros.append(
                        client.fetch_and_save(
                            task_key=f"s1:ind:{cc}:{i_slug}", tier="s1_macro", category="macro_indicators_extra", symbol=f"{cc}_{i_slug}",
                            endpoint=f"/api/1/macro/indicator/{c_part}/{i_slug}",
                            out_path=sroot / "macro_indicators_extra" / f"{cc}_{safe_name(i_slug)}.json.gz",
                        )
                    )
                if ind_coros:
                    await asyncio.gather(*ind_coros)

    await client.store.flush()
    print(f"[shard:macro_etf_fx] Finished | rem_credits={client.last_remaining}", flush=True)


async def run_shard_idx_sp500_exited_g1(client: EulerpoolClient) -> None:
    idx500_f = UNIVERSE_ROOT / "indonesia_top500.json"
    idx_all_f = UNIVERSE_ROOT / "indonesia_all_candidates.json"
    sp_ex_f = UNIVERSE_ROOT / "sp500_historical_exited.json"

    idx500 = json.loads(idx500_f.read_text()) if idx500_f.exists() else []
    idx_all = json.loads(idx_all_f.read_text()) if idx_all_f.exists() else []
    sp_ex = json.loads(sp_ex_f.read_text()) if sp_ex_f.exists() else []

    done_idx = {r["ticker"] for r in idx500}
    idx_rest = [(r["ticker"], r["code"]) for r in idx_all if r["ticker"] not in done_idx]

    if idx_rest and not client.stop_requested:
        print(f"[shard:idx_sp500_g1] Harvesting remaining {len(idx_rest)} IDX equities...", flush=True)
        await _run_company_batch(client, "idx_rest", idx_rest, GENERAL_EQUITY_ENDPOINTS + IDX_ONLY_ENDPOINTS, batch_size=20)

    exited_targets = [(r["symbol"], r["symbol"]) for r in sp_ex if r.get("symbol")]
    if exited_targets and not client.stop_requested:
        print(f"[shard:idx_sp500_g1] Harvesting {len(exited_targets)} historical exited S&P 500 companies...", flush=True)
        await _run_company_batch(client, "sp500_exited", exited_targets, GLOBAL_REST_ENDPOINTS, batch_size=25)

    targets = _load_global_targets()[:7000]
    if targets and not client.stop_requested:
        print(f"[shard:idx_sp500_g1] Harvesting Global Top 1..{len(targets)} companies...", flush=True)
        await _run_company_batch(client, "global_g1", targets, GLOBAL_TOP5000_ENDPOINTS, batch_size=25)

    # Follow up with Transcripts + NLP for us_top + global_g1
    if not client.stop_requested:
        t_jobs: list[tuple[str, str]] = []
        for tier_dir in ("us_top", "global_g1"):
            tlist_dir = RAW_ROOT / tier_dir / "transcripts_list"
            if not tlist_dir.exists():
                continue
            for gz in sorted(tlist_dir.glob("*.json.gz")):
                ident = gz.name[:-8]
                try:
                    calls = json.loads(gzip.decompress(gz.read_bytes()).decode("utf-8"))
                except Exception:
                    continue
                if not isinstance(calls, list):
                    continue
                for call in calls[:10]:
                    if isinstance(call, dict):
                        cid = call.get("id") or call.get("callId")
                        if cid is not None:
                            t_jobs.append((ident, str(cid)))
        if t_jobs:
            print(f"[shard:idx_sp500_g1] Fetching transcripts + NLP for {len(t_jobs)} calls...", flush=True)
            for i in range(0, len(t_jobs), 30):
                coros = []
                for ident, cid in t_jobs[i : i + 30]:
                    coros.append(
                        client.fetch_and_save(
                            task_key=f"s2:tr_full:{ident}:{cid}", tier="transcripts_shard2", category="transcript_full", symbol=f"{ident}_{cid}",
                            endpoint=f"/api/1/transcripts/calls/{ident}/{cid}",
                            out_path=RAW_ROOT / "transcripts_shard2" / "full" / f"{safe_name(ident)}_{cid}.json.gz",
                        )
                    )
                    coros.append(
                        client.fetch_and_save(
                            task_key=f"s2:tr_nlp:{ident}:{cid}", tier="transcripts_shard2", category="transcript_nlp", symbol=f"{ident}_{cid}",
                            endpoint=f"/api/1/transcripts/calls/{ident}/{cid}/nlp",
                            out_path=RAW_ROOT / "transcripts_shard2" / "nlp" / f"{safe_name(ident)}_{cid}.json.gz",
                        )
                    )
                await asyncio.gather(*coros)
                await client.store.flush()
                if client.stop_requested:
                    break
    await client.store.flush()
    print(f"[shard:idx_sp500_g1] Finished | rem_credits={client.last_remaining}", flush=True)


EXTRA_S5_ENDPOINTS: list[tuple[str, str]] = [
    ("margins", "/api/1/equity/margins/{symbol}"),
    ("growth", "/api/1/equity/growth/{symbol}"),
    ("ownership", "/api/1/equity/ownership/{symbol}"),
    ("etf_exposure", "/api/1/equity/etf-exposure/{symbol}"),
    ("peers", "/api/1/equity/peers/{symbol}"),
    ("returns", "/api/1/equity/returns/{symbol}"),
    ("price_change", "/api/1/equity/price-change/{symbol}"),
    ("price_metrics", "/api/1/sentiment/price-metrics/{symbol}"),
    ("shares_float", "/api/1/equity/shares-float/{symbol}"),
    ("revenue_segments", "/api/1/equity/revenue-segments/{symbol}"),
    ("insider_trades", "/api/1/equity/insider-trades/{symbol}"),
    ("short_interest", "/api/1/equity/short-interest-positions/{symbol}"),
    ("short_volume", "/api/1/equity/short-volume/{symbol}"),
    ("company_events", "/api/1/calendar/company-events?isin={symbol}&limit=500"),
    ("market_cap", "/api/1/equity/market-cap/{symbol}"),
]


def _extract_list(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for k in ("results", "data", "items", "indices", "indexes", "rows"):
            v = payload.get(k)
            if isinstance(v, list):
                return v
    return []


async def run_shard_news_msci_energy_crypto_trends(client: EulerpoolClient) -> None:
    sroot = RAW_ROOT / "shard_news_msci_energy"
    print("[shard:s5] Starting ECB/USDIDR FX, MSCI, BIS, Energy, News, Google Trends, Crypto 200..2000 & tail...", flush=True)

    # 5A. Direct macro, FX (ECB IDR since 1999 + USDIDR daily/hourly), BIS, Energy, Sector sentiment
    static_eps = [
        ("ecb_fx_idr_obs", "EURIDR", "/api/1/macro/ecb/observations/EXR%2FD.IDR.EUR.SP00.A?limit=5000"),
        ("ecb_exch_idr", "IDR", "/api/1/ecb/exchange-rates/IDR?limit=10000"),
        ("ecb_exch_usd", "USD", "/api/1/ecb/exchange-rates/USD?limit=10000"),
        ("ecb_yield_curves", "ALL", "/api/1/ecb/yield-curves?limit=5000"),
        ("fx_pair_usdidr", "USDIDR", "/api/1/market/fx/USD/IDR?range=max"),
        ("msci_catalog", "ALL", "/api/1/index/msci?limit=500"),
        ("bis_credit_gap", "ALL", "/api/1/macro/bis/credit-gap?limit=5000"),
        ("bis_debt_sec", "ALL", "/api/1/macro/bis/debt-securities?limit=5000"),
        ("bis_prop_prices", "ALL", "/api/1/macro/bis/property-prices?limit=5000"),
        ("sector_sentiment", "ALL", "/api/1/sentiment/sector-metrics"),
        ("energy_latest", "ALL", "/api/1/energy/energy/latest"),
        ("energy_crude_grades", "ALL", "/api/1/energy/crude-grades?limit=2000"),
        ("energy_lng_eu", "ALL", "/api/1/energy/lng-prices/eu?limit=2000"),
        ("equity_buybacks", "ALL", "/api/1/equity/buybacks"),
        ("equity_buybacks_daily", "ALL", "/api/1/equity/buybacks/daily"),
        ("equity_guidance", "ALL", "/api/1/equity/guidance"),
        ("news_worldwide", "ALL", "/api/1/news/worldwide"),
        ("news_econ_research", "ALL", "/api/1/news/economic-research?limit=200"),
        ("news_press_releases", "ALL", "/api/1/news/press-releases?limit=200"),
        ("price_target_latest", "ALL", "/api/1/equity/price-target-news-latest"),
        ("macro_gdp_id", "ID", "/api/1/macro/gdp/ID"),
        ("macro_gdp_us", "US", "/api/1/macro/gdp/US"),
        ("macro_ref_rates", "ALL", "/api/1/macro/reference-rates?limit=10000"),
        ("macro_repo_rates", "ALL", "/api/1/macro/repo-rates?limit=10000"),
        ("macro_fixing_rates", "ALL", "/api/1/macro/fixing-rates?limit=10000"),
        ("macro_rate_prob_hist", "ALL", "/api/1/macro/rate-probabilities/history?limit=5000"),
        ("macro_us_long_list", "ALL", "/api/1/macro/us/long-history?limit=500"),
        ("macro_us_claims", "ALL", "/api/1/macro/us/jobless-claims?limit=10000"),
        ("macro_us_fed_holdings", "ALL", "/api/1/macro/us/fed-holdings?limit=5000"),
        ("macro_us_treas_holders", "ALL", "/api/1/macro/us/treasury-holders?limit=5000"),
        ("macro_surprises", "ALL", "/api/1/macro/surprises?limit=5000"),
    ]
    for cc in ("ID", "SG", "MY", "TH", "CN"):
        static_eps.append(("macro_cb_fx_hist", f"{cc}_ALL", f"/api/1/macro/central-bank-fx?country={cc}&limit=20000"))
    for cur in ("USD", "EUR", "SGD", "JPY", "CNY", "GBP", "AUD"):
        static_eps.append(("macro_cb_fx_id", cur, f"/api/1/macro/central-bank-fx?country=ID&currency={cur}&limit=20000"))
    for vs in ("GDPC1", "PAYEMS", "CPIAUCSL", "CPILFESL", "INDPRO", "PCEPI", "PCEPILFE", "UNRATE", "WALCL", "FEDFUNDS", "RSXFS"):
        static_eps.append(("macro_vintages", vs, f"/api/1/macro/vintages/{vs}?limit=10000"))
    for cc in ("ID", "US", "GB", "JP", "DE", "SG", "CN", "AU"):
        static_eps.append(("country_insider_trades", cc, f"/api/1/equity/country-insider-trades/{cc}"))
    for mtype in ("pe", "pb", "ps", "ev_ebitda", "ev_sales"):
        static_eps.append(("market_multiples", mtype, f"/api/1/equity/market-multiples/{mtype}"))

    await asyncio.gather(
        *(
            client.fetch_and_save(
                task_key=f"s5:{cat}:{sym}", tier="s5_macro", category=cat, symbol=sym,
                endpoint=ep, out_path=sroot / cat / f"{safe_name(sym)}.json.gz",
            )
            for cat, sym, ep in static_eps
        )
    )

    # US long-history individual series (Treasury yields since 1962, CPI since 1947, inflation exp since 1982)
    us_lh_p = sroot / "macro_us_long_list" / "ALL.json.gz"
    if us_lh_p.exists() and not client.stop_requested:
        us_lh_raw = json.loads(gzip.decompress(us_lh_p.read_bytes()).decode("utf-8"))
        lh_series = [
            str(x.get("series") or x.get("id") or x)
            for x in _extract_list(us_lh_raw)
            if (isinstance(x, dict) and (x.get("series") or x.get("id"))) or isinstance(x, str)
        ]
        if lh_series:
            print(f"[shard:s5] Fetching US long-history ({len(lh_series)} series since 1947/1962)...", flush=True)
            await asyncio.gather(
                *(
                    client.fetch_and_save(
                        task_key=f"s5:us_lh:{s}", tier="s5_macro", category="macro_us_long_history", symbol=s,
                        endpoint=f"/api/1/macro/us/long-history?series={urllib.parse.quote(s, safe='')}&limit=20000",
                        out_path=sroot / "macro_us_long_history" / f"{safe_name(s)}.json.gz",
                    )
                    for s in lh_series
                )
            )

    # Kenneth French daily/monthly factors since 1926/1990 (US, Asia_Pacific_ex_Japan, Emerging, etc.)
    ff_cat_p = RAW_ROOT / "macro" / "macro_french_factors" / "ALL.json.gz"
    if ff_cat_p.exists() and not client.stop_requested:
        ff_items = json.loads(gzip.decompress(ff_cat_p.read_bytes()).decode("utf-8"))
        if isinstance(ff_items, list):
            for item in ff_items:
                reg = str(item.get("region") or "").strip()
                per = str(item.get("period") or "daily").strip()
                if not reg or client.stop_requested:
                    continue
                for p in range(3):
                    page = await client.fetch_and_save(
                        task_key=f"s5:ff:{reg}:{per}:p{p}", tier="s5_macro", category="french_factors", symbol=f"{reg}_{per}_p{p}",
                        endpoint=f"/api/1/macro/french-factors?region={urllib.parse.quote(reg, safe='')}&period={urllib.parse.quote(per, safe='')}&limit=20000&offset={p * 20000}",
                        out_path=sroot / "french_factors" / f"{safe_name(reg)}_{per}_p{p:02d}.json.gz",
                    )
                    if len(_extract_list(page)) < 20000 or client.stop_requested:
                        break

    # Jensen-Kelly-Pedersen 153 global factor returns (Indonesia + US)
    jkp_cat_p = RAW_ROOT / "macro" / "macro_factor_returns" / "ALL.json.gz"
    if jkp_cat_p.exists() and not client.stop_requested:
        jkp_items = json.loads(gzip.decompress(jkp_cat_p.read_bytes()).decode("utf-8"))
        facs = [str(x.get("factor") or "") for x in jkp_items if isinstance(x, dict) and x.get("factor")]
        if facs:
            print(f"[shard:s5] Fetching JKP factor returns ({len(facs)} factors for idn + usa)...", flush=True)
            for reg_code in ("idn", "usa"):
                for i in range(0, len(facs), 35):
                    await asyncio.gather(
                        *(
                            client.fetch_and_save(
                                task_key=f"s5:jkp:{reg_code}:{fac}", tier="s5_macro", category="jkp_factor_returns", symbol=f"{reg_code}_{fac}",
                                endpoint=f"/api/1/macro/factor-returns?factor={urllib.parse.quote(fac, safe='')}&region={reg_code}&limit=10000",
                                out_path=sroot / "jkp_factor_returns" / f"{reg_code}_{safe_name(fac)}.json.gz",
                            )
                            for fac in facs[i : i + 35]
                        )
                    )
                    if client.stop_requested:
                        break

    # World Bank observations across all harvested countries (incl. IDN, USA, CHN, SGP...)
    wb_dir = RAW_ROOT / "shard_macro_etf_fx" / "worldbank_series"
    if wb_dir.exists() and not client.stop_requested:
        wb_ids: list[str] = []
        for wf in sorted(wb_dir.glob("*.json.gz")):
            try:
                wlist = json.loads(gzip.decompress(wf.read_bytes()).decode("utf-8"))
                for x in _extract_list(wlist):
                    if isinstance(x, dict) and x.get("series_id"):
                        wb_ids.append(str(x["series_id"]))
            except Exception:
                continue
        if wb_ids:
            print(f"[shard:s5] Fetching {len(wb_ids)} World Bank series observations...", flush=True)
            for i in range(0, len(wb_ids), 35):
                await asyncio.gather(
                    *(
                        client.fetch_and_save(
                            task_key=f"s5:wb_obs:{wid}", tier="s5_macro", category="worldbank_obs", symbol=wid,
                            endpoint=f"/api/1/macro/worldbank/observations/{urllib.parse.quote(wid, safe='')}?limit=5000",
                            out_path=sroot / "worldbank_obs" / f"{safe_name(wid)}.json.gz",
                        )
                        for wid in wb_ids[i : i + 35]
                    )
                )
                if client.stop_requested:
                    break

    # Hourly USDIDR bars since 2015
    if not client.stop_requested:
        for p in range(6):
            page = await client.fetch_and_save(
                task_key=f"s5:fx_hourly:USDIDR:p{p}", tier="s5_fx", category="fx_hourly", symbol=f"USDIDR_p{p}",
                endpoint=f"/api/1/market/fx/hourly-bars?symbol=USDIDR&limit=20000&offset={p * 20000}",
                out_path=sroot / "fx_hourly" / f"USDIDR_p{p:02d}.json.gz",
            )
            if not isinstance(page, list) or len(page) < 20000 or client.stop_requested:
                break

    # Paginated coal & electricity / power generation series
    for cat, base_ep in (
        ("energy_coal_q", "/api/1/energy/coal/quarterly"),
        ("energy_elec_m", "/api/1/energy/electricity/monthly"),
        ("energy_gen_m", "/api/1/energy/generation/monthly"),
        ("energy_gen_y", "/api/1/energy/generation/yearly"),
    ):
        if client.stop_requested:
            break
        for p in range(10):
            page = await client.fetch_and_save(
                task_key=f"s5:{cat}:p{p}", tier="s5_energy", category=cat, symbol=f"p{p}",
                endpoint=f"{base_ep}?limit=5000&offset={p * 5000}",
                out_path=sroot / cat / f"page_{p:03d}.json.gz",
            )
            rows = _extract_list(page)
            if len(rows) < 5000 or client.stop_requested:
                break

    # MSCI all index levels (both local & USD where supported)
    msci_p = sroot / "msci_catalog" / "ALL.json.gz"
    if msci_p.exists() and not client.stop_requested:
        msci_raw = json.loads(gzip.decompress(msci_p.read_bytes()).decode("utf-8"))
        msci_rows = _extract_list(msci_raw)
        msci_codes = []
        for item in msci_rows:
            if isinstance(item, dict):
                code = str(item.get("code") or item.get("msci_code") or item.get("id") or "").strip()
                if code:
                    msci_codes.append(code)
        if msci_codes:
            print(f"[shard:s5] Fetching MSCI levels for {len(msci_codes)} indexes...", flush=True)
            for i in range(0, len(msci_codes), 35):
                await asyncio.gather(
                    *(
                        client.fetch_and_save(
                            task_key=f"s5:msci_levels:{code}", tier="s5_msci", category="msci_levels", symbol=code,
                            endpoint=f"/api/1/index/msci/{urllib.parse.quote(code, safe='')}/levels?currency=both&limit=20000",
                            out_path=sroot / "msci_levels" / f"{safe_name(code)}.json.gz",
                        )
                        for code in msci_codes[i : i + 35]
                    )
                )
                if client.stop_requested:
                    break

    # 5B. Paginated news archive & company sentiment + IDX500/US S&P500 headlines, Google Trends & alpha extras
    for cat, base_ep in (
        ("news_company_sentiment", "/api/1/news/company-sentiment"),
        ("news_archive", "/api/1/news/archive"),
    ):
        if client.stop_requested:
            break
        for p in range(40):
            page = await client.fetch_and_save(
                task_key=f"s5:{cat}:p{p}", tier="s5_news", category=cat, symbol=f"p{p}",
                endpoint=f"{base_ep}?limit=500&offset={p * 500}",
                out_path=sroot / cat / f"page_{p:03d}.json.gz",
            )
            rows = _extract_list(page)
            if len(rows) < 500 or client.stop_requested:
                break

    idx500_f = UNIVERSE_ROOT / "indonesia_top500.json"
    us_f = UNIVERSE_ROOT / "us_sp500_and_ipo.json"
    idx500 = json.loads(idx500_f.read_text(encoding="utf-8")) if idx500_f.exists() else []
    us_rows = json.loads(us_f.read_text(encoding="utf-8")) if us_f.exists() else []

    focus_targets: list[tuple[str, str, str, bool]] = []
    for r in idx500:
        t = str(r.get("ticker") or "").strip()
        c = str(r.get("code") or t.split(".")[0]).strip()
        if t:
            focus_targets.append((t, t, c, False))
    for r in us_rows:
        t = str(r.get("ticker") or "").strip()
        isin = str(r.get("isin") or t).strip()
        if t:
            focus_targets.append((t, isin, t, True))

    if focus_targets and not client.stop_requested:
        print(f"[shard:s5] Fetching headlines, Google Trends & equity extras for {len(focus_targets)} IDX+US equities...", flush=True)
        for i in range(0, len(focus_targets), 20):
            coros = []
            for sym, ident, code, is_us in focus_targets[i : i + 20]:
                q_sym = urllib.parse.quote(sym, safe="")
                q_id = urllib.parse.quote(ident, safe="")
                q_code = urllib.parse.quote(code, safe="")
                coros.extend([
                    client.fetch_and_save(
                        task_key=f"s5:headlines:{sym}", tier="s5_focus", category="news_headlines", symbol=sym,
                        endpoint=f"/api/1/news/headlines/{q_id}?limit=50",
                        out_path=sroot / "news_headlines" / f"{safe_name(sym)}.json.gz",
                    ),
                    client.fetch_and_save(
                        task_key=f"s5:gtrends:{sym}", tier="s5_focus", category="google_trends", symbol=sym,
                        endpoint=f"/api/1/alternative/google-trends/{q_code}?limit=365",
                        out_path=sroot / "google_trends" / f"{safe_name(sym)}.json.gz",
                    ),
                    client.fetch_and_save(
                        task_key=f"s5:mcap:{sym}", tier="s5_focus", category="market_cap", symbol=sym,
                        endpoint=f"/api/1/equity/market-cap/{q_sym}",
                        out_path=sroot / "market_cap" / f"{safe_name(sym)}.json.gz",
                    ),
                    client.fetch_and_save(
                        task_key=f"s5:rel_move:{sym}", tier="s5_focus", category="relative_move", symbol=sym,
                        endpoint=f"/api/1/equity/relative-move/{q_sym}",
                        out_path=sroot / "relative_move" / f"{safe_name(sym)}.json.gz",
                    ),
                    client.fetch_and_save(
                        task_key=f"s5:quality:{sym}", tier="s5_focus", category="quality_scores", symbol=sym,
                        endpoint=f"/api/1/equity/quality-scores/{q_code}",
                        out_path=sroot / "quality_scores" / f"{safe_name(sym)}.json.gz",
                    ),
                    client.fetch_and_save(
                        task_key=f"s5:div_safety:{sym}", tier="s5_focus", category="dividend_safety", symbol=sym,
                        endpoint=f"/api/1/equity/dividend-safety/{q_code}",
                        out_path=sroot / "dividend_safety" / f"{safe_name(sym)}.json.gz",
                    ),
                    client.fetch_and_save(
                        task_key=f"s5:pt_news:{sym}", tier="s5_focus", category="price_target_news", symbol=sym,
                        endpoint=f"/api/1/equity/price-target-news/{q_id}?limit=100",
                        out_path=sroot / "price_target_news" / f"{safe_name(sym)}.json.gz",
                    ),
                    client.fetch_and_save(
                        task_key=f"s5:social_sent:{sym}", tier="s5_focus", category="social_sentiment", symbol=sym,
                        endpoint=f"/api/1/sentiment/social-sentiment/{q_id}",
                        out_path=sroot / "social_sentiment" / f"{safe_name(sym)}.json.gz",
                    ),
                ])
                if is_us:
                    coros.append(
                        client.fetch_and_save(
                            task_key=f"s5:sec_ftd:{sym}", tier="s5_focus", category="sec_ftd", symbol=sym,
                            endpoint=f"/api/1/equity/sec-ftd/{q_code}",
                            out_path=sroot / "sec_ftd" / f"{safe_name(sym)}.json.gz",
                        )
                    )
            await asyncio.gather(*coros)
            await client.store.flush()
            if client.stop_requested:
                break

    # 5C. Crypto ranks 200..2000 profiles & historical quotes
    if not client.stop_requested:
        clist = await client.fetch_and_save(
            task_key="s5:crypto_list:200_2000", tier="s5_crypto", category="crypto_list", symbol="200_2000",
            endpoint="/api/1/crypto/list/200/2000",
            out_path=sroot / "crypto_list" / "200_2000.json.gz",
        )
        c_syms: list[str] = []
        for x in _extract_list(clist):
            if isinstance(x, dict):
                s = str(x.get("symbol") or x.get("id") or "").strip()
                if s:
                    c_syms.append(s)
            elif isinstance(x, str) and x.strip():
                c_syms.append(x.strip())
        if c_syms and not client.stop_requested:
            print(f"[shard:s5] Fetching Crypto 200..2000 ({len(c_syms)} coins) profiles & quotes...", flush=True)
            c_coros = []
            for s in c_syms:
                q_s = urllib.parse.quote(s, safe="")
                c_coros.extend([
                    client.fetch_and_save(
                        task_key=f"s5:crypto_prof:{s}", tier="s5_crypto", category="crypto_profile", symbol=s,
                        endpoint=f"/api/1/crypto/profile/{q_s}",
                        out_path=sroot / "crypto_profile" / f"{safe_name(s)}.json.gz",
                    ),
                    client.fetch_and_save(
                        task_key=f"s5:crypto_quotes:{s}", tier="s5_crypto", category="crypto_quotes", symbol=s,
                        endpoint=f"/api/1/crypto/quotes/{q_s}?startdate=1420070400000",
                        out_path=sroot / "crypto_quotes" / f"{safe_name(s)}.json.gz",
                    ),
                ])
            for i in range(0, len(c_coros), 40):
                await asyncio.gather(*c_coros[i : i + 40])
                await client.store.flush()
                if client.stop_requested:
                    break

    # 5D. Tail drain across Global Top 20,000 extra endpoints until credits reach 0
    if not client.stop_requested:
        tail_targets = _load_global_targets()[:20000]
        if tail_targets:
            print(f"[shard:s5] Draining extra endpoints on {len(tail_targets)} global equities (global_extra_s5)...", flush=True)
            await _run_company_batch(client, "global_extra_s5", tail_targets, EXTRA_S5_ENDPOINTS, batch_size=30)

    await client.store.flush()
    print(f"[shard:s5] Finished | stop_reason='{client.stop_reason}' | rem_credits={client.last_remaining}", flush=True)


async def run_shard_global_range(client: EulerpoolClient, shard_name: str, start_idx: int, end_idx: Optional[int]) -> None:
    targets = _load_global_targets()[start_idx:end_idx]
    print(f"[shard:{shard_name}] Harvesting {len(targets)} global equities (slice {start_idx}:{end_idx})...", flush=True)
    if targets:
        await _run_company_batch(client, shard_name, targets, GLOBAL_G2_G3_ENDPOINTS, batch_size=30)
    await client.store.flush()
    print(f"[shard:{shard_name}] Finished | stop_reason='{client.stop_reason}' | rem_credits={client.last_remaining}", flush=True)


async def async_main(args: argparse.Namespace) -> None:
    token = load_api_key()
    SHARD_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    db_path = SHARD_CHECKPOINT_DIR / f"shard_{args.shard}.sqlite"
    store = CheckpointStore(db_path, batch_size=50)

    async with EulerpoolClient(
        token,
        store,
        concurrency=args.concurrency,
        min_remaining=args.min_remaining,
        min_free_gb=args.min_free_gb,
    ) as client:
        if args.shard == "macro_etf_fx":
            await run_shard_macro_etf_fx(client)
        elif args.shard == "idx_rest_sp500_exited_g1":
            await run_shard_idx_sp500_exited_g1(client)
        elif args.shard == "global_g2":
            await run_shard_global_range(client, "global_g2", 7000, 22000)
        elif args.shard == "global_g3":
            await run_shard_global_range(client, "global_g3", 22000, None)
        elif args.shard == "news_msci_energy_crypto_trends":
            await run_shard_news_msci_energy_crypto_trends(client)
        else:
            raise ValueError(f"Unknown shard: {args.shard}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel sharded Eulerpool harvester")
    parser.add_argument(
        "--shard",
        required=True,
        choices=[
            "macro_etf_fx",
            "idx_rest_sp500_exited_g1",
            "global_g2",
            "global_g3",
            "news_msci_energy_crypto_trends",
        ],
    )
    parser.add_argument("--concurrency", type=int, default=35)
    parser.add_argument("--min-remaining", type=int, default=0)
    parser.add_argument("--min-free-gb", type=float, default=25.0)
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
