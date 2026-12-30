#!/usr/bin/env python3
"""
Resumable, rate-limit-aware async harvester for Eulerpool Financial Data API.

Targets:
  - Phase A (discover): Indonesia Top 500 non-penny equities (>= Rp 200) + Full S&P 500 + Top 100 US IPO (>= $5)
  - Phase B (macro):    IDX PIHPS food prices, KSEI investor-types, macro ID/US, yields, FX, 136 commodities, factor returns, IPO calendars
  - Phase C (equities): Deep historical OHLCV candles, quarterly/annual financials, valuation, dividends, splits, KPIs, ownership, risk exposure
  - Phase D (parquet):  Numeric-coerced ZSTD Parquet consolidation under data/eulerpool/parquet/
  - Phase E (drain):    Tier 4A..4E (remaining IDX + exited S&P500 -> Global Top 5,000 -> Transcripts+NLP -> Deep Macro FRED/IMF/ECB/Futures -> Remaining global equities) until credits reach 0

Security: Reads EULERPOOL_API_KEY exclusively from .env; never prints or stores tokens.
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import pathlib
import re
import shutil
import sqlite3
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline.blacklist import BLACKLIST_UNIVERSE  # noqa: E402
from pipeline.universe import IDX_UNIVERSE, KOMPAS100, LQ45  # noqa: E402

ENV_PATH = REPO_ROOT / ".env"
OUT_ROOT = REPO_ROOT / "data" / "eulerpool"
RAW_ROOT = OUT_ROOT / "raw"
UNIVERSE_ROOT = OUT_ROOT / "universes"
PARQUET_ROOT = OUT_ROOT / "parquet"
CHECKPOINT_DB = OUT_ROOT / "checkpoint.sqlite"
SUMMARY_PATH = OUT_ROOT / "harvest_summary.json"
BASE_URL = "https://api.eulerpool.com"

SPAC_EXCLUDE_RE = re.compile(
    r"\b(acquisition\s+corp|spac|blank\s+check|merger\s+corp|capital\s+acquisition|"
    r"holdings\s+acquisition|warrant|warrants|units|rights|closed[\s-]end|etf|fund|trust)\b",
    re.IGNORECASE,
)
NUMERIC_STR_RE = re.compile(r"^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?$")
NON_NUMERIC_COLS = {
    "ticker", "symbol", "code", "isin", "cik", "wkn", "cusip", "postalCode", "phone",
    "date", "timestamp", "period", "quarterPeriod", "payDate", "recordDate", "declarationDate",
    "filingDate", "reportDate", "listing_date", "announced_date", "start_date", "end_date",
    "as_of", "as_of_date", "updated_at", "ipo", "founded", "fiscalYearEnd", "year",
    "country", "country_code", "country_iso3", "currency", "exchange", "stockExchange",
    "sector", "industry", "name", "series", "series_id", "series_key", "factor",
}

GENERAL_EQUITY_ENDPOINTS: list[tuple[str, str]] = [
    ("candles", "/api/1/equity/candles/{symbol}?range=max"),
    ("profile", "/api/1/equity/profile/{symbol}"),
    ("overview", "/api/1/equity/overview/{symbol}"),
    ("valuation_history", "/api/1/equity/valuation-history/{symbol}"),
    ("fundamentals_q", "/api/1/equity/fundamentals-quarterly/{symbol}"),
    ("income_annual", "/api/1/equity/incomestatement/{symbol}"),
    ("income_q", "/api/1/equity/income-statement-quarterly/{symbol}"),
    ("balance_annual", "/api/1/equity/balancesheet/{symbol}"),
    ("balance_q", "/api/1/equity/balance-sheet-quarterly/{symbol}"),
    ("cashflow_annual", "/api/1/equity/cashflowstatement/{symbol}"),
    ("cashflow_q", "/api/1/equity/cashflow-statement-quarterly/{symbol}"),
    ("dividends", "/api/1/equity/dividends/{symbol}"),
    ("splits", "/api/1/equity/splits/{symbol}"),
    ("shares_outstanding", "/api/1/equity/shares-outstanding/{symbol}"),
    ("shares_float", "/api/1/equity/shares-float/{symbol}"),
    ("margins", "/api/1/equity/margins/{symbol}"),
    ("growth", "/api/1/equity/growth/{symbol}"),
    ("metrics", "/api/1/equity/metrics/{symbol}"),
    ("kpi", "/api/1/equity/kpi/{symbol}"),
    ("aaqs", "/api/1/equity/aaqs/{symbol}"),
    ("ownership", "/api/1/equity/ownership/{symbol}"),
    ("etf_exposure", "/api/1/equity/etf-exposure/{symbol}"),
    ("peers", "/api/1/equity/peers/{symbol}"),
    ("returns", "/api/1/equity/returns/{symbol}"),
    ("price_change", "/api/1/equity/price-change/{symbol}"),
    ("financials_ltm", "/api/1/equity/financials-ltm/{symbol}"),
    ("revenue_segments", "/api/1/equity/revenue-segments/{symbol}"),
    ("price_metrics", "/api/1/sentiment/price-metrics/{symbol}"),
    ("risk_exposure", "/api/1/risk-models/exposure/{symbol}"),
    ("earnings_cal", "/api/1/calendar/earnings-by-symbol/{symbol}"),
    ("company_events", "/api/1/calendar/company-events?isin={symbol}&limit=500"),
]

IDX_ONLY_ENDPOINTS: list[tuple[str, str]] = [
    ("ksei_securities", "/api/1/reference/securities/indonesia?code={code}&limit=5000"),
    ("ksei_investor_types", "/api/1/ownership/indonesia/investor-types?code={code}&limit=5000"),
]

US_EXTRA_ENDPOINTS: list[tuple[str, str]] = [
    ("insider_trades", "/api/1/equity/insider-trades/{symbol}"),
    ("short_interest", "/api/1/equity/short-interest-positions/{symbol}"),
    ("short_volume", "/api/1/equity/short-volume/{symbol}"),
    ("dividend_quality", "/api/1/equity/dividend-quality/{symbol}"),
    ("insider_sentiment", "/api/1/sentiment/insider-sentiment/{symbol}"),
    ("news_sentiment", "/api/1/sentiment/news-sentiment/{symbol}"),
    ("research_news", "/api/1/research/news/{symbol}"),
    ("transcripts_list", "/api/1/transcripts/calls/{symbol}?limit=20"),
]

GLOBAL_TOP5000_ENDPOINTS: list[tuple[str, str]] = [
    ("candles", "/api/1/equity/candles/{symbol}?range=max"),
    ("overview", "/api/1/equity/overview/{symbol}"),
    ("fundamentals_q", "/api/1/equity/fundamentals-quarterly/{symbol}"),
    ("income_q", "/api/1/equity/income-statement-quarterly/{symbol}"),
    ("balance_q", "/api/1/equity/balance-sheet-quarterly/{symbol}"),
    ("cashflow_q", "/api/1/equity/cashflow-statement-quarterly/{symbol}"),
    ("valuation_history", "/api/1/equity/valuation-history/{symbol}"),
    ("dividends", "/api/1/equity/dividends/{symbol}"),
    ("splits", "/api/1/equity/splits/{symbol}"),
    ("shares_outstanding", "/api/1/equity/shares-outstanding/{symbol}"),
    ("metrics", "/api/1/equity/metrics/{symbol}"),
    ("kpi", "/api/1/equity/kpi/{symbol}"),
    ("aaqs", "/api/1/equity/aaqs/{symbol}"),
    ("margins", "/api/1/equity/margins/{symbol}"),
    ("growth", "/api/1/equity/growth/{symbol}"),
    ("ownership", "/api/1/equity/ownership/{symbol}"),
    ("risk_exposure", "/api/1/risk-models/exposure/{symbol}"),
    ("earnings_cal", "/api/1/calendar/earnings-by-symbol/{symbol}"),
    ("insider_trades", "/api/1/equity/insider-trades/{symbol}"),
    ("short_interest", "/api/1/equity/short-interest-positions/{symbol}"),
    ("transcripts_list", "/api/1/transcripts/calls/{symbol}?limit=20"),
]

GLOBAL_REST_ENDPOINTS: list[tuple[str, str]] = [
    ("candles", "/api/1/equity/candles/{symbol}?range=max"),
    ("overview", "/api/1/equity/overview/{symbol}"),
    ("fundamentals_q", "/api/1/equity/fundamentals-quarterly/{symbol}"),
    ("valuation_history", "/api/1/equity/valuation-history/{symbol}"),
    ("income_q", "/api/1/equity/income-statement-quarterly/{symbol}"),
    ("balance_q", "/api/1/equity/balance-sheet-quarterly/{symbol}"),
    ("cashflow_q", "/api/1/equity/cashflow-statement-quarterly/{symbol}"),
    ("dividends", "/api/1/equity/dividends/{symbol}"),
    ("splits", "/api/1/equity/splits/{symbol}"),
    ("metrics", "/api/1/equity/metrics/{symbol}"),
    ("risk_exposure", "/api/1/risk-models/exposure/{symbol}"),
    ("earnings_cal", "/api/1/calendar/earnings-by-symbol/{symbol}"),
]

FUTURES_PRODUCTS = (
    "CL", "BZ", "RB", "HO", "NG", "TTF", "JKM", "CU",
    "GC", "SI", "HG", "PL", "PA", "HRC",
    "ZC", "ZS", "ZW", "KE", "ZL", "ZM", "ZR",
    "LE", "GF", "HE", "DC", "ES", "NQ",
)


def load_api_key() -> str:
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("EULERPOOL_API_KEY="):
                val = s.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    env_val = os.environ.get("EULERPOOL_API_KEY", "").strip()
    if env_val:
        return env_val
    raise RuntimeError(f"EULERPOOL_API_KEY missing from {ENV_PATH} and environment")


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def free_disk_gb(path: pathlib.Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / (1024 ** 3)


def count_payload_rows(payload: Any) -> int:
    if isinstance(payload, list):
        return len(payload)
    if isinstance(payload, dict):
        for k in ("results", "data", "valuationData", "historical", "kpi", "indicators", "exposures", "history", "observations"):
            v = payload.get(k)
            if isinstance(v, list):
                return len(v)
        return 1 if payload else 0
    return 0


class CheckpointStore:
    def __init__(self, db_path: pathlib.Path, batch_size: int = 50):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA busy_timeout=30000;")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                task_key TEXT PRIMARY KEY,
                tier TEXT NOT NULL,
                category TEXT NOT NULL,
                symbol TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                status TEXT NOT NULL,
                http_code INTEGER,
                bytes INTEGER NOT NULL DEFAULT 0,
                rows INTEGER NOT NULL DEFAULT 0,
                remaining INTEGER,
                error TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, tier, category)")
        self.conn.commit()
        self._lock = asyncio.Lock()
        self._pending: list[tuple] = []
        self._batch_size = batch_size

    def get_completed_keys(self) -> set[str]:
        rows = self.conn.execute(
            "SELECT task_key FROM tasks WHERE status IN ('done', 'not_found', 'forbidden')"
        ).fetchall()
        return {r[0] for r in rows}

    def get_forbidden_categories(self) -> set[str]:
        rows = self.conn.execute(
            "SELECT category, COUNT(*) FROM tasks WHERE status = 'forbidden' GROUP BY category HAVING COUNT(*) >= 3"
        ).fetchall()
        return {r[0] for r in rows}

    def _flush_sync(self) -> None:
        if not self._pending:
            return
        self.conn.executemany(
            """
            INSERT INTO tasks (task_key, tier, category, symbol, endpoint, status, http_code, bytes, rows, remaining, error, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_key) DO UPDATE SET
                status=excluded.status,
                http_code=excluded.http_code,
                bytes=excluded.bytes,
                rows=excluded.rows,
                remaining=excluded.remaining,
                error=excluded.error,
                updated_at=excluded.updated_at
            """,
            self._pending,
        )
        self.conn.commit()
        self._pending.clear()

    async def flush(self) -> None:
        async with self._lock:
            self._flush_sync()

    async def record(
        self,
        task_key: str,
        tier: str,
        category: str,
        symbol: str,
        endpoint: str,
        status: str,
        http_code: Optional[int],
        n_bytes: int,
        n_rows: int,
        remaining: Optional[int],
        error: Optional[str] = None,
    ) -> None:
        row = (
            task_key,
            tier,
            category,
            symbol,
            endpoint,
            status,
            http_code,
            n_bytes,
            n_rows,
            remaining,
            error,
            now_utc_iso(),
        )
        async with self._lock:
            self._pending.append(row)
            if len(self._pending) >= self._batch_size:
                self._flush_sync()

    def stats(self) -> dict[str, Any]:
        self._flush_sync()
        rows = self.conn.execute(
            "SELECT tier, status, COUNT(*), COALESCE(SUM(bytes), 0), COALESCE(SUM(rows), 0) FROM tasks GROUP BY tier, status"
        ).fetchall()
        latest_rem = self.conn.execute(
            "SELECT remaining FROM tasks WHERE remaining IS NOT NULL ORDER BY updated_at DESC LIMIT 1"
        ).fetchone()
        return {
            "by_tier_status": [
                {"tier": r[0], "status": r[1], "count": r[2], "raw_bytes": r[3], "rows": r[4]} for r in rows
            ],
            "latest_remaining_credits": latest_rem[0] if latest_rem else None,
        }


class EulerpoolClient:
    def __init__(
        self,
        token: str,
        store: CheckpointStore,
        concurrency: int = 35,
        min_remaining: int = 0,
        min_free_gb: float = 20.0,
    ):
        self.token = token
        self.store = store
        self.sem = asyncio.Semaphore(concurrency)
        self.concurrency = concurrency
        self.min_remaining = min_remaining
        self.min_free_gb = min_free_gb
        self.zero_or_low_hits = 0
        self.stop_requested = False
        self.stop_reason = ""
        self.last_remaining: Optional[int] = None
        self.forbidden_counts: dict[str, int] = {}
        self.disabled_categories: set[str] = store.get_forbidden_categories()
        self.completed_keys: set[str] = store.get_completed_keys()
        self._client: Optional[httpx.AsyncClient] = None
        self._cooldown_until: float = 0.0
        self._started_at: float = time.monotonic()
        self.counts = {"done": 0, "not_found": 0, "forbidden": 0, "error": 0}

    async def __aenter__(self) -> "EulerpoolClient":
        limits = httpx.Limits(max_connections=self.concurrency + 20, max_keepalive_connections=self.concurrency)
        self._client = httpx.AsyncClient(
            base_url=BASE_URL,
            timeout=httpx.Timeout(45.0, connect=15.0),
            limits=limits,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/json",
                "User-Agent": "Folium-Eulerpool-Harvester/2.1",
            },
        )
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.store.flush()
        if self._client:
            await self._client.aclose()

    def _check_disk_guard(self) -> bool:
        if (self.counts["done"] + self.counts["not_found"] + self.counts["error"]) % 200 == 0:
            gb = free_disk_gb(OUT_ROOT)
            if gb < self.min_free_gb:
                self.stop_requested = True
                self.stop_reason = f"Low disk space ({gb:.1f} GB < {self.min_free_gb:.1f} GB)"
                return False
        return True

    def _update_credit_guard(self, headers: httpx.Headers, status_code: int, body_text: str = "") -> Optional[int]:
        rem_raw = headers.get("x-ratelimit-remaining")
        if rem_raw and rem_raw.isdigit():
            rem = int(rem_raw)
            self.last_remaining = rem
            if rem <= self.min_remaining:
                self.zero_or_low_hits += 1
                if self.zero_or_low_hits >= 2:
                    self.stop_requested = True
                    self.stop_reason = f"Credit floor reached (remaining={rem} <= min_remaining={self.min_remaining})"
            else:
                self.zero_or_low_hits = 0
            if status_code == 429 and rem == 0 and any(w in body_text.lower() for w in ("month", "quota", "credit", "exhaust")):
                self.stop_requested = True
                self.stop_reason = "Monthly Eulerpool credit quota exhausted (429, remaining=0)"
            return rem
        return None

    def _maybe_log_progress(self) -> None:
        total = sum(self.counts.values())
        if total > 0 and total % 500 == 0:
            elapsed = max(0.1, time.monotonic() - self._started_at)
            rate = total / elapsed
            gb = free_disk_gb(OUT_ROOT)
            print(
                f"[progress] total={total} rate={rate:.1f}/s done={self.counts['done']} "
                f"404={self.counts['not_found']} 403={self.counts['forbidden']} err={self.counts['error']} "
                f"rem_credits={self.last_remaining} free_gb={gb:.1f}",
                flush=True,
            )

    async def request_json(
        self,
        method: str,
        endpoint: str,
        *,
        json_body: Any = None,
        max_retries: int = 4,
    ) -> tuple[int, Any, Optional[int], Optional[str]]:
        assert self._client is not None
        delay = 1.0
        for attempt in range(max_retries + 1):
            if self.stop_requested or not self._check_disk_guard():
                return 0, None, self.last_remaining, self.stop_reason or "Stopped"
            now_mono = time.monotonic()
            if self._cooldown_until > now_mono:
                await asyncio.sleep(self._cooldown_until - now_mono)
            try:
                async with self.sem:
                    if method == "POST":
                        resp = await self._client.post(endpoint, json=json_body)
                    else:
                        resp = await self._client.get(endpoint)
                snippet = "" if resp.status_code == 200 else resp.text.replace(self.token, "[REDACTED]")[:240]
                rem = self._update_credit_guard(resp.headers, resp.status_code, snippet)
                if resp.status_code == 200:
                    return 200, resp.json(), rem, None
                if resp.status_code in (400, 403, 404):
                    return resp.status_code, None, rem, snippet
                if resp.status_code == 429 or resp.status_code >= 500:
                    if self.stop_requested:
                        return resp.status_code, None, rem, snippet
                    retry_after = resp.headers.get("retry-after")
                    wait_s = float(retry_after) if retry_after and retry_after.isdigit() else delay
                    wait_s = min(wait_s, 20.0)
                    if resp.status_code == 429:
                        self._cooldown_until = max(self._cooldown_until, time.monotonic() + min(wait_s, 5.0))
                    if attempt < max_retries:
                        await asyncio.sleep(wait_s)
                        delay = min(delay * 2.0, 20.0)
                        continue
                    return resp.status_code, None, rem, snippet
                return resp.status_code, None, rem, snippet
            except Exception as exc:
                if attempt < max_retries:
                    await asyncio.sleep(delay)
                    delay = min(delay * 2.0, 20.0)
                    continue
                msg = f"{type(exc).__name__}: {str(exc).replace(self.token, '[REDACTED]')[:200]}"
                return 0, None, self.last_remaining, msg
        return 0, None, self.last_remaining, "Max retries exceeded"

    async def fetch_and_save(
        self,
        *,
        task_key: str,
        tier: str,
        category: str,
        symbol: str,
        endpoint: str,
        out_path: pathlib.Path,
        allow_403_breaker: bool = True,
    ) -> Optional[Any]:
        if self.stop_requested or (allow_403_breaker and category in self.disabled_categories):
            return None
        if task_key in self.completed_keys and out_path.exists():
            try:
                return json.loads(gzip.decompress(out_path.read_bytes()).decode("utf-8"))
            except Exception:
                pass
        elif task_key in self.completed_keys:
            return None

        code, data, rem, err = await self.request_json("GET", endpoint)
        if code == 200 and data is not None:
            raw_bytes = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
            tmp_path.write_bytes(gzip.compress(raw_bytes, compresslevel=6))
            tmp_path.replace(out_path)
            n_rows = count_payload_rows(data)
            await self.store.record(task_key, tier, category, symbol, endpoint, "done", 200, len(raw_bytes), n_rows, rem)
            self.completed_keys.add(task_key)
            self.forbidden_counts[category] = 0
            self.counts["done"] += 1
            self._maybe_log_progress()
            return data

        if code == 404:
            await self.store.record(task_key, tier, category, symbol, endpoint, "not_found", 404, 0, 0, rem, err)
            self.completed_keys.add(task_key)
            self.counts["not_found"] += 1
            self._maybe_log_progress()
            return None

        if code == 403:
            if allow_403_breaker:
                self.forbidden_counts[category] = self.forbidden_counts.get(category, 0) + 1
                if self.forbidden_counts[category] >= 3:
                    self.disabled_categories.add(category)
                    print(f"[circuit-breaker] Disabled category '{category}' after 3 consecutive 403s", flush=True)
            await self.store.record(task_key, tier, category, symbol, endpoint, "forbidden", 403, 0, 0, rem, err)
            self.completed_keys.add(task_key)
            self.counts["forbidden"] += 1
            self._maybe_log_progress()
            return None

        await self.store.record(task_key, tier, category, symbol, endpoint, "error", code, 0, 0, rem, err)
        self.counts["error"] += 1
        self._maybe_log_progress()
        return None


def _to_float(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        f = float(v)
        return f if f == f else None
    except Exception:
        return None


def _latest_candle_close(candles_payload: Any) -> Optional[float]:
    if isinstance(candles_payload, list) and candles_payload:
        last = candles_payload[-1]
        if isinstance(last, dict):
            return _to_float(last.get("close") or last.get("adjusted_close"))
    return None


async def ensure_global_equity_list(client: EulerpoolClient) -> list[dict[str, Any]]:
    UNIVERSE_ROOT.mkdir(parents=True, exist_ok=True)
    global_list_file = UNIVERSE_ROOT / "global_equity_list.json"
    if global_list_file.exists():
        rows = json.loads(global_list_file.read_text(encoding="utf-8"))
        if rows:
            return rows

    print("[discover:global] Fetching full /api/1/equity/list (up to 40,000 stocks)...", flush=True)
    global_stocks: list[dict[str, Any]] = []
    for p_idx, offset in enumerate(range(0, 60000, 2000)):
        page = await client.fetch_and_save(
            task_key=f"drain:equity_list:p{p_idx}",
            tier="global_list",
            category="equity_list",
            symbol=f"p{p_idx}",
            endpoint=f"/api/1/equity/list?limit=2000&offset={offset}",
            out_path=RAW_ROOT / "global_list" / f"page_{p_idx:03d}.json.gz",
        )
        if not isinstance(page, dict):
            break
        batch_res = page.get("results", [])
        if not batch_res:
            break
        global_stocks.extend(batch_res)
        total = page.get("total") or 0
        if len(batch_res) < 2000 or (total and offset + len(batch_res) >= total) or client.stop_requested:
            break
    global_list_file.write_text(json.dumps(global_stocks, indent=2), encoding="utf-8")
    await client.store.flush()
    print(f"[discover:global] Saved {len(global_stocks)} global equities -> {global_list_file}", flush=True)
    return global_stocks


async def discover_indonesia_top500(client: EulerpoolClient, global_stocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    UNIVERSE_ROOT.mkdir(parents=True, exist_ok=True)
    out_file = UNIVERSE_ROOT / "indonesia_top500.json"
    all_cand_file = UNIVERSE_ROOT / "indonesia_all_candidates.json"

    valid_idx_re = re.compile(r"^[A-Z0-9]{4,5}\.JK$")
    blacklist_set = {t.upper() for t in BLACKLIST_UNIVERSE}
    candidates: dict[str, dict[str, Any]] = {}

    def _add_candidate(raw_ticker: str, payload: dict[str, Any]) -> None:
        t = raw_ticker.strip().upper()
        if not t:
            return
        full_t = t if "." in t else f"{t}.JK"
        if not valid_idx_re.match(full_t) or full_t in blacklist_set:
            return
        candidates.setdefault(full_t, {"ticker": full_t, "code": full_t.removesuffix(".JK"), **payload})

    for t in IDX_UNIVERSE:
        _add_candidate(t, {"source": "idx_universe"})

    # Merge ALL Indonesian equities (ISIN starts with ID) from Eulerpool /equity/list
    id_from_global = 0
    for row in global_stocks:
        if not isinstance(row, dict):
            continue
        isin = str(row.get("isin") or "").strip().upper()
        raw_t = str(row.get("ticker") or "").strip().upper()
        if not isin.startswith("ID") or not raw_t:
            continue
        if "." in raw_t and not raw_t.endswith(".JK"):
            continue
        id_from_global += 1
        _add_candidate(
            raw_t,
            {
                "isin": isin,
                "name": row.get("name"),
                "sector": row.get("sector"),
                "source": "equity_list_id",
            },
        )
    print(f"[discover:id] Found {id_from_global} Indonesian ISINs in /equity/list", flush=True)

    # Fetch live USDIDR rate for normalizing USD-reporting Indonesian blue chips (e.g. BREN, BYAN, AMMN, ADRO)
    usdidr = 16200.0
    fx_code, fx_data, _, _ = await client.request_json("GET", "/api/1/market/fx/daily-bars?pair=USDIDR&limit=5")
    if fx_code == 200 and isinstance(fx_data, list) and fx_data:
        for row in reversed(fx_data):
            rate = _to_float(row.get("close")) if isinstance(row, dict) else None
            if rate and rate > 1000.0:
                usdidr = rate
                break
    print(f"[discover:id] Using USDIDR={usdidr:.2f} for USD-reporting IDX normalization", flush=True)

    # Try screener object format too
    code, screen_res, _, err = await client.request_json(
        "POST",
        "/api/1/screener/screen",
        json_body={"filters": [{"id": "country", "value": ["ID"], "equality": "IN"}], "limit": 2000},
    )
    if code == 200 and isinstance(screen_res, list):
        print(f"[discover:id] Screener returned {len(screen_res)} Indonesian securities", flush=True)
        for row in screen_res:
            if not isinstance(row, dict):
                continue
            raw_t = str(row.get("ticker") or "").strip().upper()
            _add_candidate(
                raw_t,
                {
                    "isin": row.get("isin"),
                    "name": row.get("name"),
                    "sector": row.get("sector"),
                    "industry": row.get("industry"),
                    "mcap_screen": _to_float(row.get("marketCap")),
                    "source": "screener+idx",
                },
            )
    else:
        print(f"[discover:id] Screener skipped (code={code}: {err}); using equity/list + IDX_UNIVERSE", flush=True)

    # Include 2018+ IDX IPOs from worldwide IPO history
    h_code, h_data, _, _ = await client.request_json(
        "GET", "/api/1/calendar/ipos/history?from=2018-01-01&limit=5000"
    )
    if h_code == 200 and isinstance(h_data, list):
        for row in h_data:
            if not isinstance(row, dict):
                continue
            rc = str(row.get("code") or "").strip().upper()
            ex = str(row.get("exchange") or "").upper()
            if rc.endswith(".JK") or "IDX" in ex or "JAKARTA" in ex or "INDONESIA" in ex:
                _add_candidate(rc, {"name": row.get("name"), "source": "ipo_history_idx"})

    for t in list(LQ45) + list(KOMPAS100):
        _add_candidate(t, {"source": "lq45_kompas"})

    all_cand_list = sorted(candidates.values(), key=lambda x: x["ticker"])
    all_cand_file.write_text(json.dumps(all_cand_list, indent=2), encoding="utf-8")
    print(f"[discover:id] Probing overview/profile for {len(candidates)} IDX candidates...", flush=True)

    async def probe_idx(ticker: str, meta_row: dict[str, Any]) -> Optional[dict[str, Any]]:
        ov_path = RAW_ROOT / "idx500" / "overview" / f"{safe_name(ticker)}.json.gz"
        ov = await client.fetch_and_save(
            task_key=f"idx500:overview:{ticker}",
            tier="idx500",
            category="overview",
            symbol=ticker,
            endpoint=f"/api/1/equity/overview/{ticker}",
            out_path=ov_path,
        )
        price = _to_float(ov.get("price")) if isinstance(ov, dict) else None
        mcap = _to_float(ov.get("marketCap")) if isinstance(ov, dict) else None
        shares = _to_float(ov.get("sharesOutstanding")) if isinstance(ov, dict) else None
        currency = str(ov.get("currency", "")).upper() if isinstance(ov, dict) else ""
        isin = ov.get("isin") if isinstance(ov, dict) else meta_row.get("isin")
        name = ov.get("name") if isinstance(ov, dict) else meta_row.get("name")
        sector = ov.get("sector") if isinstance(ov, dict) else meta_row.get("sector")
        industry = ov.get("industry") if isinstance(ov, dict) else meta_row.get("industry")
        ipo = ov.get("ipo") if isinstance(ov, dict) else None

        if price is None or mcap is None:
            prof_path = RAW_ROOT / "idx500" / "profile" / f"{safe_name(ticker)}.json.gz"
            prof = await client.fetch_and_save(
                task_key=f"idx500:profile:{ticker}",
                tier="idx500",
                category="profile",
                symbol=ticker,
                endpoint=f"/api/1/equity/profile/{ticker}",
                out_path=prof_path,
            )
            if isinstance(prof, dict):
                mcap = mcap or _to_float(prof.get("mcap"))
                shares = shares or _to_float(prof.get("shares"))
                currency = currency or str(prof.get("currency", "")).upper()
                isin = isin or prof.get("isin")
                name = name or prof.get("name")
                sector = sector or prof.get("sector")
                industry = industry or prof.get("industry")
                ipo = ipo or prof.get("ipo")

        if mcap is None:
            mcap = meta_row.get("mcap_screen")

        if currency not in ("", "IDR", "USD"):
            return None

        price_idr: Optional[float] = None
        mcap_idr: float = float(mcap or 0.0)

        if currency == "USD":
            mcap_idr = float(mcap or 0.0) * usdidr
            # Candles are always quoted in the listing's exchange currency (IDR for .JK)
            c_code, c_data, _, _ = await client.request_json("GET", f"/api/1/equity/candles/{ticker}?range=1m")
            if c_code == 200:
                price_idr = _latest_candle_close(c_data)
            if price_idr is None and price is not None:
                price_idr = price * usdidr
        else:
            price_idr = price
            if price_idr is None:
                pm_path = RAW_ROOT / "idx500" / "price_metrics" / f"{safe_name(ticker)}.json.gz"
                pm = await client.fetch_and_save(
                    task_key=f"idx500:price_metrics:{ticker}",
                    tier="idx500",
                    category="price_metrics",
                    symbol=ticker,
                    endpoint=f"/api/1/sentiment/price-metrics/{ticker}",
                    out_path=pm_path,
                )
                if isinstance(pm, dict):
                    w52h = _to_float(pm.get("week_52_high"))
                    w52l = _to_float(pm.get("week_52_low"))
                    if mcap and shares and shares > 0:
                        price_idr = mcap / shares
                    elif w52h and w52l:
                        price_idr = (w52h + w52l) / 2.0
            if price_idr is None:
                c_code, c_data, _, _ = await client.request_json("GET", f"/api/1/equity/candles/{ticker}?range=1m")
                if c_code == 200:
                    price_idr = _latest_candle_close(c_data)

        if price_idr is None or price_idr < 200.0:
            return None

        return {
            "ticker": ticker,
            "code": ticker.removesuffix(".JK"),
            "isin": isin,
            "name": name,
            "sector": sector,
            "industry": industry,
            "reporting_currency": currency or "IDR",
            "price_idr": round(price_idr, 2),
            "mcap_idr": round(mcap_idr, 2),
            "price": round(price_idr, 2),
            "mcap": round(mcap_idr, 2),
            "shares": shares,
            "ipo": ipo,
            "in_lq45": ticker in LQ45,
            "in_kompas100": ticker in KOMPAS100,
        }

    probed = await asyncio.gather(*(probe_idx(t, m) for t, m in candidates.items()))
    non_penny = [r for r in probed if r is not None]
    non_penny.sort(key=lambda r: (r.get("mcap_idr") or 0.0, r.get("price_idr") or 0.0), reverse=True)
    top500 = non_penny[:500]
    for idx, row in enumerate(top500, 1):
        row["rank"] = idx

    out_file.write_text(json.dumps(top500, indent=2), encoding="utf-8")
    await client.store.flush()
    print(f"[discover:id] Passing non-penny (>= Rp 200): {len(non_penny)}; saved top {len(top500)} -> {out_file}", flush=True)
    return top500


async def discover_us_sp500_and_ipo(client: EulerpoolClient) -> list[dict[str, Any]]:
    UNIVERSE_ROOT.mkdir(parents=True, exist_ok=True)
    out_file = UNIVERSE_ROOT / "us_sp500_and_ipo.json"
    exited_file = UNIVERSE_ROOT / "sp500_historical_exited.json"

    # 1. Fetch full S&P 500 membership history (since 1996)
    sp_rows: list[dict[str, Any]] = []
    for p_idx, offset in enumerate(range(0, 6000, 1500)):
        page = await client.fetch_and_save(
            task_key=f"macro:sp500_history:p{p_idx}",
            tier="macro",
            category="sp500_history",
            symbol=f"SP500_p{p_idx}",
            endpoint=f"/api/1/index/sp500/history?limit=1500&offset={offset}",
            out_path=RAW_ROOT / "macro" / "sp500_history" / f"SP500_p{p_idx}.json.gz",
        )
        if not isinstance(page, list) or not page:
            break
        sp_rows.extend(page)
        if len(page) < 1500:
            break

    active_sp500_tickers: dict[str, dict[str, Any]] = {}
    exited_sp500: dict[str, dict[str, Any]] = {}
    for row in sp_rows:
        if not isinstance(row, dict):
            continue
        end_d = row.get("end_date")
        t_cur = str(row.get("current_ticker") or row.get("ticker") or "").strip().upper()
        t_orig = str(row.get("ticker") or "").strip().upper()
        eod_code = str(row.get("eod_code") or "").strip()
        if not end_d:
            if t_cur:
                active_sp500_tickers[t_cur] = row
        else:
            key = eod_code or t_cur or t_orig
            if key and key not in active_sp500_tickers:
                exited_sp500[key] = {
                    "symbol": eod_code or t_cur or t_orig,
                    "ticker": t_orig,
                    "current_ticker": t_cur,
                    "cik": row.get("cik"),
                    "start_date": row.get("start_date"),
                    "end_date": end_d,
                }

    exited_list = [v for k, v in exited_sp500.items() if k not in active_sp500_tickers]
    exited_file.write_text(json.dumps(exited_list, indent=2), encoding="utf-8")
    print(f"[discover:sp500] Active S&P 500={len(active_sp500_tickers)}, historical exited={len(exited_list)}", flush=True)

    async def probe_us_overview(ticker: str, *, allow_non_us_country: bool = False) -> Optional[dict[str, Any]]:
        candidates_to_try = [ticker]
        if "." in ticker:
            candidates_to_try.append(ticker.replace(".", "-"))
        ov = None
        used_sym = ticker
        for sym_try in candidates_to_try:
            ov_path = RAW_ROOT / "us_top" / "overview" / f"{safe_name(sym_try)}.json.gz"
            ov = await client.fetch_and_save(
                task_key=f"us_top:overview:{sym_try}",
                tier="us_top",
                category="overview",
                symbol=sym_try,
                endpoint=f"/api/1/equity/overview/{sym_try}",
                out_path=ov_path,
            )
            if isinstance(ov, dict):
                used_sym = sym_try
                break
        if not isinstance(ov, dict):
            return None
        country = str(ov.get("country") or "").upper()
        currency = str(ov.get("currency") or "").upper()
        price = _to_float(ov.get("price"))
        mcap = _to_float(ov.get("marketCap"))
        name = str(ov.get("name") or "")
        if not allow_non_us_country and country not in ("US", "USA", "UNITED STATES", "IE", "GB", "NL", "CH", "BM"):
            return None
        if currency and currency != "USD":
            return None
        if price is None or price < 1.0 or not mcap or mcap <= 0:
            return None
        return {
            "ticker": used_sym,
            "isin": ov.get("isin"),
            "name": name,
            "country": country,
            "sector": ov.get("sector"),
            "industry": ov.get("industry"),
            "currency": "USD",
            "price": price,
            "mcap": mcap,
            "ipo": ov.get("ipo"),
        }

    sp500_probed = [
        r for r in await asyncio.gather(*(probe_us_overview(t, allow_non_us_country=True) for t in sorted(active_sp500_tickers))) if r
    ]
    print(f"[discover:sp500] Verified {len(sp500_probed)} S&P 500 equities with live overview", flush=True)

    # 2. Top 100 US IPO Companies (post-2018 listings & recent IPOs, >= $5 non-penny)
    ipo_rows: list[dict[str, Any]] = []
    cal_data = await client.fetch_and_save(
        task_key="macro:calendar_ipo",
        tier="macro",
        category="ipo_calendar",
        symbol="ALL",
        endpoint="/api/1/calendar/ipo",
        out_path=RAW_ROOT / "macro" / "ipo_calendar" / "calendar_ipo.json.gz",
    )
    if isinstance(cal_data, list):
        ipo_rows.extend(cal_data)

    for page_idx, offset in enumerate(range(0, 20000, 5000)):
        page = await client.fetch_and_save(
            task_key=f"macro:ipos_listings_2018_p{page_idx}",
            tier="macro",
            category="ipo_listings",
            symbol=f"p{page_idx}",
            endpoint=f"/api/1/calendar/ipos/listings?from=2018-01-01&limit=5000&offset={offset}",
            out_path=RAW_ROOT / "macro" / "ipo_listings" / f"listings_p{page_idx}.json.gz",
        )
        if not isinstance(page, list) or not page:
            break
        ipo_rows.extend(page)
        if len(page) < 5000:
            break

    ipo_candidates: dict[str, dict[str, Any]] = {}
    for row in ipo_rows:
        if not isinstance(row, dict):
            continue
        t = str(row.get("ticker") or row.get("symbol") or "").strip().upper()
        name = str(row.get("name") or "")
        desc = str(row.get("security_description") or "")
        sec_type = str(row.get("security_type") or "").upper()
        status = str(row.get("status") or "").lower()
        currency = str(row.get("currency") or "USD").upper()
        listing_date = str(row.get("listing_date") or row.get("date") or "")[:10]
        if not t or "." in t or len(t) > 5 or not t.isalpha():
            continue
        if currency != "USD":
            continue
        if status in ("withdrawn", "postponed", "rumor", "unconfirmed"):
            continue
        if sec_type and sec_type not in ("CS", "AD", "DR", ""):
            continue
        if SPAC_EXCLUDE_RE.search(name) or SPAC_EXCLUDE_RE.search(desc):
            continue
        if listing_date and listing_date < "2018-01-01":
            continue
        offer_size = _to_float(row.get("offer_size") or row.get("offerSize")) or 0.0
        shares_off = _to_float(row.get("shares_offered") or row.get("shares")) or 0.0
        issue_px = _to_float(row.get("issue_price") or row.get("price")) or 0.0
        score = offer_size or (shares_off * issue_px)
        prev = ipo_candidates.get(t)
        if prev is None or score > prev["ipo_score"]:
            ipo_candidates[t] = {
                "ticker": t,
                "isin": row.get("isin"),
                "name": name,
                "listing_date": listing_date,
                "ipo_score": score,
            }

    top_ipo_pool = sorted(ipo_candidates.values(), key=lambda x: (x["ipo_score"], x["listing_date"]), reverse=True)[:320]
    ipo_probed = [
        r for r in await asyncio.gather(*(probe_us_overview(x["ticker"], allow_non_us_country=True) for x in top_ipo_pool)) if r
    ]
    ipo_filtered = [
        r for r in ipo_probed
        if (r.get("price") or 0.0) >= 5.0
        and not SPAC_EXCLUDE_RE.search(r.get("name") or "")
        and (not r.get("ipo") or str(r.get("ipo"))[:10] >= "2018-01-01")
    ]
    ipo_filtered.sort(key=lambda r: r["mcap"], reverse=True)
    us_top_ipo = ipo_filtered[:100]

    merged: dict[str, dict[str, Any]] = {}
    for row in sorted(sp500_probed, key=lambda r: r["mcap"], reverse=True):
        r = dict(row)
        r["is_sp500"] = True
        r["is_us_top_ipo"] = False
        merged[r["ticker"]] = r

    for rank, row in enumerate(us_top_ipo, 1):
        t = row["ticker"]
        if t in merged:
            merged[t]["is_us_top_ipo"] = True
            merged[t]["us_ipo_rank"] = rank
        else:
            r = dict(row)
            r["is_sp500"] = False
            r["is_us_top_ipo"] = True
            r["us_ipo_rank"] = rank
            merged[t] = r

    final_us = sorted(merged.values(), key=lambda r: r["mcap"], reverse=True)
    out_file.write_text(json.dumps(final_us, indent=2), encoding="utf-8")
    await client.store.flush()
    print(f"[discover:us] Saved {len(final_us)} unique US companies (S&P 500 + Top 100 IPO) -> {out_file}", flush=True)
    return final_us


async def harvest_macro(client: EulerpoolClient) -> None:
    print("[macro] Harvesting Indonesia institutional, macro, commodities, FX, yields & risk factors...", flush=True)

    for label, category, base_ep, limit in (
        ("id_food", "id_food_prices", "/api/1/alternative/indonesia/food-prices", 20000),
        ("id_ksei", "id_ksei_investor_types", "/api/1/ownership/indonesia/investor-types", 5000),
    ):
        for p in range(25):
            offset = p * limit
            ep = f"{base_ep}?limit={limit}&offset={offset}"
            data = await client.fetch_and_save(
                task_key=f"macro:{label}:p{p}",
                tier="macro",
                category=category,
                symbol=f"p{p}",
                endpoint=ep,
                out_path=RAW_ROOT / "macro" / category / f"page_{p:03d}.json.gz",
            )
            if not isinstance(data, list) or len(data) < limit or client.stop_requested:
                break

    for p in range(5):
        offset = p * 5000
        data = await client.fetch_and_save(
            task_key=f"macro:ipos_history:p{p}",
            tier="macro",
            category="ipo_history",
            symbol=f"p{p}",
            endpoint=f"/api/1/calendar/ipos/history?limit=5000&offset={offset}",
            out_path=RAW_ROOT / "macro" / "ipo_history" / f"page_{p:03d}.json.gz",
        )
        if not isinstance(data, list) or len(data) < 5000 or client.stop_requested:
            break

    single_endpoints = [
        ("macro_countries", "ALL", "/api/1/macro/countries"),
        ("macro_country_id", "ID", "/api/1/macro/country/ID"),
        ("macro_country_us", "US", "/api/1/macro/country/US"),
        ("macro_policy_rates", "ALL", "/api/1/macro/policy-rates?limit=10000"),
        ("macro_cb_rates", "ALL", "/api/1/macro/central-bank-rates"),
        ("macro_cb_fx", "ALL", "/api/1/macro/central-bank-fx"),
        ("macro_credit_spreads", "ALL", "/api/1/macro/credit-spreads"),
        ("macro_financial_conditions", "ALL", "/api/1/macro/financial-conditions"),
        ("macro_surprise_index", "ALL", "/api/1/macro/surprise-index"),
        ("macro_factor_returns", "ALL", "/api/1/macro/factor-returns"),
        ("macro_french_factors", "ALL", "/api/1/macro/french-factors"),
        ("cb_meetings", "ALL", "/api/1/calendar/central-bank-meetings?limit=1000"),
        ("risk_factors", "ALL", "/api/1/risk-models/factors"),
        ("risk_factor_returns", "D_2000", "/api/1/risk-models/factor-returns?frequency=D&from=2000-01-01"),
        ("risk_covariance", "ALL", "/api/1/risk-models/covariance"),
        ("nasdaq_ndx", "NDX", "/api/1/index/nasdaq-members?code=NDX&limit=5000"),
        ("fear_and_greed", "ALL", "/api/1/alternative/fear-and-greed"),
        ("cboe_indices", "ALL", "/api/1/market/cboe/indices"),
        ("market_breadth", "ALL", "/api/1/market/breadth"),
        ("commodity_all", "ALL", "/api/1/commodity/prices"),
        ("sovereign_risk", "ALL", "/api/1/bonds/sovereign-risk?limit=5000"),
    ]
    coros = [
        client.fetch_and_save(
            task_key=f"macro:{cat}:{sym}",
            tier="macro",
            category=cat,
            symbol=sym,
            endpoint=ep,
            out_path=RAW_ROOT / "macro" / cat / f"{safe_name(sym)}.json.gz",
        )
        for cat, sym, ep in single_endpoints
    ]
    for c in ("ID", "US", "JP", "CN", "DE", "GB", "SG"):
        coros.append(
            client.fetch_and_save(
                task_key=f"macro:gov_yields:{c}",
                tier="macro",
                category="gov_yields",
                symbol=c,
                endpoint=f"/api/1/bonds/government-yields?country={c}&limit=20000",
                out_path=RAW_ROOT / "macro" / "gov_yields" / f"{c}.json.gz",
            )
        )
    for pair in ("USDIDR", "EURUSD", "USDJPY", "USDCNH", "USDSGD", "AUDUSD", "GBPUSD", "XAUUSD", "XAGUSD"):
        coros.append(
            client.fetch_and_save(
                task_key=f"macro:fx_daily:{pair}",
                tier="macro",
                category="fx_daily",
                symbol=pair,
                endpoint=f"/api/1/market/fx/daily-bars?pair={pair}&limit=5000",
                out_path=RAW_ROOT / "macro" / "fx_daily" / f"{pair}.json.gz",
            )
        )
    await asyncio.gather(*coros)

    comm_path = RAW_ROOT / "macro" / "commodity_all" / "ALL.json.gz"
    if comm_path.exists() and not client.stop_requested:
        comms = json.loads(gzip.decompress(comm_path.read_bytes()).decode("utf-8"))
        symbols = sorted({str(c["symbol"]) for c in comms if isinstance(c, dict) and c.get("symbol")})
        print(f"[macro] Fetching 3650d history for {len(symbols)} commodities...", flush=True)
        await asyncio.gather(
            *(
                client.fetch_and_save(
                    task_key=f"macro:commodity_hist:{sym}",
                    tier="macro",
                    category="commodity_hist",
                    symbol=sym,
                    endpoint=f"/api/1/commodity/prices/{sym}?days=3650",
                    out_path=RAW_ROOT / "macro" / "commodity_hist" / f"{safe_name(sym)}.json.gz",
                )
                for sym in symbols
            )
        )

    macro_jobs = []
    for c_code, default_slug in (("ID", "indonesia"), ("US", "united-states")):
        c_path = RAW_ROOT / "macro" / f"macro_country_{c_code.lower()}" / f"{c_code}.json.gz"
        if c_path.exists():
            c_data = json.loads(gzip.decompress(c_path.read_bytes()).decode("utf-8"))
            for ind in c_data.get("indicators", []):
                if not isinstance(ind, dict):
                    continue
                slug_raw = str(ind.get("slug") or ind.get("url") or "").strip("/")
                if not slug_raw:
                    continue
                parts = slug_raw.split("/")
                country_part, ind_slug = (parts[0], parts[-1]) if len(parts) >= 2 else (default_slug, parts[0])
                macro_jobs.append(
                    client.fetch_and_save(
                        task_key=f"macro:ind:{c_code}:{ind_slug}",
                        tier="macro",
                        category="macro_indicators",
                        symbol=f"{c_code}_{ind_slug}",
                        endpoint=f"/api/1/macro/indicator/{country_part}/{ind_slug}",
                        out_path=RAW_ROOT / "macro" / "macro_indicators" / f"{c_code}_{safe_name(ind_slug)}.json.gz",
                    )
                )
    if macro_jobs and not client.stop_requested:
        print(f"[macro] Fetching {len(macro_jobs)} ID & US macro indicator profiles...", flush=True)
        await asyncio.gather(*macro_jobs)
    await client.store.flush()


async def _run_company_batch(
    client: EulerpoolClient,
    tier: str,
    rows: list[tuple[str, str]],
    endpoints: list[tuple[str, str]],
    batch_size: int = 20,
) -> None:
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        coros = []
        for symbol, code in batch:
            for cat, tmpl in endpoints:
                ep = tmpl.format(symbol=symbol, code=code)
                coros.append(
                    client.fetch_and_save(
                        task_key=f"{tier}:{cat}:{symbol}",
                        tier=tier,
                        category=cat,
                        symbol=symbol,
                        endpoint=ep,
                        out_path=RAW_ROOT / tier / cat / f"{safe_name(symbol)}.json.gz",
                    )
                )
        await asyncio.gather(*coros)
        await client.store.flush()
        if client.stop_requested:
            print(f"[{tier}] Stopped at {i + len(batch)}/{len(rows)}: {client.stop_reason}", flush=True)
            break
        if (i + len(batch)) % 100 == 0 or (i + len(batch)) == len(rows):
            print(f"  [{tier}] {min(i + len(batch), len(rows))}/{len(rows)} | rem_credits={client.last_remaining}", flush=True)


async def harvest_equities(client: EulerpoolClient, *, limit_tickers: Optional[int] = None) -> None:
    idx_file = UNIVERSE_ROOT / "indonesia_top500.json"
    us_file = UNIVERSE_ROOT / "us_sp500_and_ipo.json"
    if not us_file.exists():
        us_file = UNIVERSE_ROOT / "us_top_companies.json"

    idx_rows = json.loads(idx_file.read_text(encoding="utf-8")) if idx_file.exists() else []
    us_rows = json.loads(us_file.read_text(encoding="utf-8")) if us_file.exists() else []
    if limit_tickers:
        idx_rows = idx_rows[:limit_tickers]
        us_rows = us_rows[:limit_tickers]

    print(f"[equities] Harvesting {len(idx_rows)} Indonesia Top non-penny companies...", flush=True)
    await _run_company_batch(
        client,
        "idx500",
        [(r["ticker"], r["code"]) for r in idx_rows],
        GENERAL_EQUITY_ENDPOINTS + IDX_ONLY_ENDPOINTS,
        batch_size=20,
    )

    if not client.stop_requested:
        print(f"[equities] Harvesting {len(us_rows)} US S&P 500 + Top 100 IPO companies...", flush=True)
        await _run_company_batch(
            client,
            "us_top",
            [(r["ticker"], r["ticker"]) for r in us_rows],
            GENERAL_EQUITY_ENDPOINTS + US_EXTRA_ENDPOINTS,
            batch_size=20,
        )


async def harvest_drain(client: EulerpoolClient) -> None:
    print(f"[drain] Starting exhaustive credit drain (rem={client.last_remaining}, min={client.min_remaining})...", flush=True)

    idx500_file = UNIVERSE_ROOT / "indonesia_top500.json"
    idx_all_file = UNIVERSE_ROOT / "indonesia_all_candidates.json"
    us_file = UNIVERSE_ROOT / "us_sp500_and_ipo.json"
    sp_exited_file = UNIVERSE_ROOT / "sp500_historical_exited.json"

    idx500_rows = json.loads(idx500_file.read_text(encoding="utf-8")) if idx500_file.exists() else []
    idx_all_rows = json.loads(idx_all_file.read_text(encoding="utf-8")) if idx_all_file.exists() else []
    us_rows = json.loads(us_file.read_text(encoding="utf-8")) if us_file.exists() else []
    sp_exited_rows = json.loads(sp_exited_file.read_text(encoding="utf-8")) if sp_exited_file.exists() else []

    done_tickers = {r["ticker"] for r in idx500_rows} | {r["ticker"] for r in us_rows}
    done_isins = {r["isin"] for r in idx500_rows + us_rows if r.get("isin")}

    # 4A-1: Remaining IDX equities
    idx_rest = [(r["ticker"], r["code"]) for r in idx_all_rows if r["ticker"] not in done_tickers]
    if idx_rest and not client.stop_requested:
        print(f"[drain:4A] Harvesting remaining {len(idx_rest)} IDX equities...", flush=True)
        await _run_company_batch(client, "idx_rest", idx_rest, GENERAL_EQUITY_ENDPOINTS + IDX_ONLY_ENDPOINTS, batch_size=20)
        done_tickers.update(t for t, _ in idx_rest)

    # 4A-2: Exited historical S&P 500 companies (survivorship-bias-free backtest/ML)
    exited_targets = [(r["symbol"], r["symbol"]) for r in sp_exited_rows if r.get("symbol") and r["symbol"] not in done_tickers]
    if exited_targets and not client.stop_requested:
        print(f"[drain:4A] Harvesting {len(exited_targets)} historical exited S&P 500 companies...", flush=True)
        await _run_company_batch(client, "sp500_exited", exited_targets, GLOBAL_REST_ENDPOINTS, batch_size=25)
        done_tickers.update(t for t, _ in exited_targets)

    # 4B: Global Top 5,000
    global_stocks = await ensure_global_equity_list(client)
    global_targets: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for row in global_stocks:
        if not isinstance(row, dict):
            continue
        isin = str(row.get("isin") or "").strip().upper()
        ticker = str(row.get("ticker") or "").strip().upper()
        ident = isin or ticker
        if not ident or ident in seen_ids or isin in done_isins or ticker in done_tickers:
            continue
        seen_ids.add(ident)
        global_targets.append((ident, ticker or ident))

    top5000 = global_targets[:5000]
    rest_global = global_targets[5000:]

    if top5000 and not client.stop_requested:
        print(f"[drain:4B] Harvesting Global Top {len(top5000)} companies...", flush=True)
        await _run_company_batch(client, "global_top5000", top5000, GLOBAL_TOP5000_ENDPOINTS, batch_size=25)

    # 4C: Earnings Call Transcripts + NLP
    if not client.stop_requested:
        t_jobs = []
        for tier_dir in ("us_top", "global_top5000"):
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
                for call in calls[:12]:
                    if not isinstance(call, dict):
                        continue
                    cid = call.get("id") or call.get("callId")
                    if cid is not None:
                        t_jobs.append((ident, str(cid)))
        if t_jobs:
            print(f"[drain:4C] Fetching full transcripts + NLP for {len(t_jobs)} earnings calls...", flush=True)
            for i in range(0, len(t_jobs), 30):
                coros = []
                for ident, cid in t_jobs[i : i + 30]:
                    coros.append(
                        client.fetch_and_save(
                            task_key=f"transcript:{ident}:{cid}:full",
                            tier="transcripts",
                            category="transcript_full",
                            symbol=f"{ident}_{cid}",
                            endpoint=f"/api/1/transcripts/calls/{ident}/{cid}",
                            out_path=RAW_ROOT / "transcripts" / "full" / f"{safe_name(ident)}_{cid}.json.gz",
                        )
                    )
                    coros.append(
                        client.fetch_and_save(
                            task_key=f"transcript:{ident}:{cid}:nlp",
                            tier="transcripts",
                            category="transcript_nlp",
                            symbol=f"{ident}_{cid}",
                            endpoint=f"/api/1/transcripts/calls/{ident}/{cid}/nlp",
                            out_path=RAW_ROOT / "transcripts" / "nlp" / f"{safe_name(ident)}_{cid}.json.gz",
                        )
                    )
                await asyncio.gather(*coros)
                await client.store.flush()
                if client.stop_requested:
                    break

    # 4D: Deep Global Macro (FRED, IMF, ECB, Futures Curves, Shipping, G20/ASEAN)
    if not client.stop_requested:
        print("[drain:4D] Harvesting deep global macro (FRED, IMF, ECB, Futures Curves, Shipping, G20/ASEAN)...", flush=True)
        catalogs = [
            ("fred_series", "ALL", "/api/1/macro/fred/series"),
            ("imf_series", "ALL", "/api/1/macro/imf/series"),
            ("ecb_series", "ALL", "/api/1/macro/ecb/series"),
            ("macro_oecd", "ALL", "/api/1/macro/oecd"),
            ("macro_nat_stats", "ALL", "/api/1/macro/national-statistics"),
            ("macro_breakeven", "ALL", "/api/1/macro/breakeven-inflation"),
            ("shipping_indexes", "ALL", "/api/1/shipping/freight-indexes"),
            ("shipping_chokepoints", "ALL", "/api/1/shipping/chokepoints"),
        ]
        coros = [
            client.fetch_and_save(
                task_key=f"macro_deep:{cat}:{sym}",
                tier="macro_deep",
                category=cat,
                symbol=sym,
                endpoint=ep,
                out_path=RAW_ROOT / "macro_deep" / cat / f"{sym}.json.gz",
            )
            for cat, sym, ep in catalogs
        ]
        for prod in FUTURES_PRODUCTS:
            coros.append(
                client.fetch_and_save(
                    task_key=f"macro_deep:fcurve:{prod}",
                    tier="macro_deep",
                    category="futures_curve",
                    symbol=prod,
                    endpoint=f"/api/1/commodity/futures-curve/{prod}",
                    out_path=RAW_ROOT / "macro_deep" / "futures_curve" / f"{prod}.json.gz",
                )
            )
            coros.append(
                client.fetch_and_save(
                    task_key=f"macro_deep:fcurve_hist:{prod}",
                    tier="macro_deep",
                    category="futures_curve_hist",
                    symbol=prod,
                    endpoint=f"/api/1/commodity/futures-curve/{prod}/history?days=3650",
                    out_path=RAW_ROOT / "macro_deep" / "futures_curve_hist" / f"{prod}.json.gz",
                )
            )
        for p in range(10):
            coros.append(
                client.fetch_and_save(
                    task_key=f"macro_deep:shipping_rates:p{p}",
                    tier="macro_deep",
                    category="shipping_rates",
                    symbol=f"p{p}",
                    endpoint=f"/api/1/shipping/freight-rates?limit=20000&offset={p * 20000}",
                    out_path=RAW_ROOT / "macro_deep" / "shipping_rates" / f"page_{p:03d}.json.gz",
                )
            )
        await asyncio.gather(*coros)

        for cat_dir, obs_cat, ep_tmpl, key_field, max_n in (
            ("fred_series", "fred_obs", "/api/1/macro/fred/observations/{k}?limit=5000", "series_id", 2000),
            ("imf_series", "imf_obs", "/api/1/macro/imf/observations/{k}?limit=5000", "series_id", 1500),
            ("ecb_series", "ecb_obs", "/api/1/macro/ecb/observations/{k}?limit=5000", "series_key", 1000),
        ):
            cat_p = RAW_ROOT / "macro_deep" / cat_dir / "ALL.json.gz"
            if cat_p.exists() and not client.stop_requested:
                items = json.loads(gzip.decompress(cat_p.read_bytes()).decode("utf-8"))
                if isinstance(items, list):
                    ids = [str(x[key_field]) for x in items if isinstance(x, dict) and x.get(key_field)][:max_n]
                    print(f"[drain:4D] Fetching {len(ids)} {obs_cat} time series...", flush=True)
                    for i in range(0, len(ids), 40):
                        await asyncio.gather(
                            *(
                                client.fetch_and_save(
                                    task_key=f"macro_deep:{obs_cat}:{sid}",
                                    tier="macro_deep",
                                    category=obs_cat,
                                    symbol=sid,
                                    endpoint=ep_tmpl.format(k=urllib.parse.quote(sid, safe="")),
                                    out_path=RAW_ROOT / "macro_deep" / obs_cat / f"{safe_name(sid)}.json.gz",
                                )
                                for sid in ids[i : i + 40]
                            )
                        )
                        if client.stop_requested:
                            break

        for cc in ("CN", "JP", "SG", "IN", "DE", "GB", "AU", "KR", "MY", "TH", "VN", "PH", "BR"):
            if client.stop_requested:
                break
            await client.fetch_and_save(
                task_key=f"macro_deep:country:{cc}",
                tier="macro_deep",
                category="macro_countries_extra",
                symbol=cc,
                endpoint=f"/api/1/macro/country/{cc}",
                out_path=RAW_ROOT / "macro_deep" / "macro_countries_extra" / f"{cc}.json.gz",
            )

    # 4E: Remaining global equities until credits hit 0
    if rest_global and not client.stop_requested:
        print(f"[drain:4E] Draining remaining credits across {len(rest_global)} global equities...", flush=True)
        await _run_company_batch(client, "global_rest", rest_global, GLOBAL_REST_ENDPOINTS, batch_size=40)

    await client.store.flush()
    print(f"[drain] Finished drain stage | stop_reason='{client.stop_reason}' | rem_credits={client.last_remaining}", flush=True)


def _sanitize_scalar(v: Any) -> Any:
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return json.dumps(v, ensure_ascii=False)


def _write_parquet_records(records: list[dict[str, Any]], out_path: pathlib.Path) -> int:
    if not records:
        return 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    col_types: dict[str, set[type]] = {}
    cleaned: list[dict[str, Any]] = []
    for row in records:
        c_row = {str(k): _sanitize_scalar(v) for k, v in row.items()}
        cleaned.append(c_row)
        for k, v in c_row.items():
            if v is not None:
                col_types.setdefault(k, set()).add(type(v))

    # Coerce numeric strings cleanly to float64 when safe
    numeric_str_cols: set[str] = set()
    for k, ts in col_types.items():
        if k in NON_NUMERIC_COLS or ts != {str}:
            continue
        vals = [r[k] for r in cleaned if r.get(k) is not None]
        if vals and all(isinstance(v, str) and NUMERIC_STR_RE.match(v.strip()) for v in vals[:500]) and all(
            isinstance(v, str) and NUMERIC_STR_RE.match(v.strip()) for v in vals
        ):
            numeric_str_cols.add(k)

    for k in numeric_str_cols:
        col_types[k] = {float}

    mixed_str_cols = {k for k, ts in col_types.items() if str in ts and (int in ts or float in ts or bool in ts)}
    mixed_float_cols = {k for k, ts in col_types.items() if float in ts and int in ts and str not in ts}

    if numeric_str_cols or mixed_str_cols or mixed_float_cols:
        for c_row in cleaned:
            for k in numeric_str_cols:
                if c_row.get(k) is not None:
                    c_row[k] = float(c_row[k])
            for k in mixed_str_cols:
                if c_row.get(k) is not None:
                    c_row[k] = str(c_row[k])
            for k in mixed_float_cols:
                v = c_row.get(k)
                if isinstance(v, int) and not isinstance(v, bool):
                    c_row[k] = float(v)

    if len(cleaned) <= 250_000:
        table = pa.Table.from_pylist(cleaned)
        pq.write_table(table, str(out_path), compression="zstd")
        return table.num_rows

    all_cols = sorted({k for r in cleaned for k in r.keys()})
    first_chunk = pa.Table.from_pylist([{k: r.get(k) for k in all_cols} for r in cleaned[:100_000]])
    schema = first_chunk.schema
    total_rows = 0
    with pq.ParquetWriter(str(out_path), schema, compression="zstd") as writer:
        writer.write_table(first_chunk)
        total_rows += first_chunk.num_rows
        for i in range(100_000, len(cleaned), 100_000):
            chunk = pa.Table.from_pylist([{k: r.get(k) for k in all_cols} for r in cleaned[i : i + 100_000]], schema=schema)
            writer.write_table(chunk)
            total_rows += chunk.num_rows
    return total_rows


def _load_gz_dir_records(
    directory: pathlib.Path,
    *,
    extract_keys: Optional[tuple[str, ...]] = None,
    add_symbol_col: bool = True,
) -> list[dict[str, Any]]:
    if not directory.exists():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(directory.glob("*.json.gz")):
        sym = p.name[:-8]
        try:
            payload = json.loads(gzip.decompress(p.read_bytes()).decode("utf-8"))
        except Exception:
            continue
        rows = payload
        if extract_keys and isinstance(payload, dict):
            for ek in extract_keys:
                if ek in payload:
                    rows = payload[ek]
                    break
        if isinstance(rows, list):
            for r in rows:
                if isinstance(r, dict):
                    item = dict(r)
                    if add_symbol_col:
                        item["symbol"] = sym
                        if "ticker" not in item:
                            item["ticker"] = sym
                    out.append(item)
        elif isinstance(rows, dict) and rows:
            item = dict(rows)
            if add_symbol_col:
                item["symbol"] = sym
                if "ticker" not in item:
                    item["ticker"] = sym
            out.append(item)
    return out


def build_all_parquets(store: CheckpointStore) -> dict[str, Any]:
    PARQUET_ROOT.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"tables": {}, "checkpoint": store.stats(), "generated_at": now_utc_iso()}

    for fname, pq_name in (
        ("indonesia_top500.json", "idx_top500_universe.parquet"),
        ("us_sp500_and_ipo.json", "us_sp500_and_ipo_universe.parquet"),
    ):
        uf = UNIVERSE_ROOT / fname
        if uf.exists():
            rows = json.loads(uf.read_text(encoding="utf-8"))
            n = _write_parquet_records(rows, PARQUET_ROOT / pq_name)
            summary["tables"][pq_name] = {"rows": n}

    equity_specs: list[tuple[str, str, Optional[tuple[str, ...]], str]] = [
        ("idx500", "candles", None, "idx_top500_candles.parquet"),
        ("idx500", "overview", None, "idx_top500_overviews.parquet"),
        ("idx500", "price_metrics", None, "idx_top500_price_metrics.parquet"),
        ("idx500", "returns", None, "idx_top500_returns.parquet"),
        ("idx500", "fundamentals_q", None, "idx_top500_fundamentals_q.parquet"),
        ("idx500", "income_q", None, "idx_top500_income_q.parquet"),
        ("idx500", "income_annual", None, "idx_top500_income_annual.parquet"),
        ("idx500", "balance_q", None, "idx_top500_balance_q.parquet"),
        ("idx500", "balance_annual", None, "idx_top500_balance_annual.parquet"),
        ("idx500", "cashflow_q", None, "idx_top500_cashflow_q.parquet"),
        ("idx500", "cashflow_annual", None, "idx_top500_cashflow_annual.parquet"),
        ("idx500", "financials_ltm", None, "idx_top500_financials_ltm.parquet"),
        ("idx500", "valuation_history", ("valuationData",), "idx_top500_valuation_history.parquet"),
        ("idx500", "metrics", ("historical",), "idx_top500_metrics_historical.parquet"),
        ("idx500", "kpi", ("kpi",), "idx_top500_kpi.parquet"),
        ("idx500", "aaqs", None, "idx_top500_aaqs.parquet"),
        ("idx500", "margins", None, "idx_top500_margins.parquet"),
        ("idx500", "growth", None, "idx_top500_growth.parquet"),
        ("idx500", "dividends", None, "idx_top500_dividends.parquet"),
        ("idx500", "splits", None, "idx_top500_splits.parquet"),
        ("idx500", "shares_outstanding", None, "idx_top500_shares_outstanding.parquet"),
        ("idx500", "ownership", None, "idx_top500_ownership.parquet"),
        ("idx500", "ksei_securities", None, "idx_top500_ksei_securities.parquet"),
        ("idx500", "ksei_investor_types", None, "idx_top500_ksei_investor_types.parquet"),
        ("idx500", "risk_exposure", ("exposures",), "idx_top500_risk_exposure.parquet"),
        ("idx500", "earnings_cal", None, "idx_top500_earnings_calendar.parquet"),
        ("us_top", "candles", None, "us_sp500_candles.parquet"),
        ("us_top", "overview", None, "us_sp500_overviews.parquet"),
        ("us_top", "price_metrics", None, "us_sp500_price_metrics.parquet"),
        ("us_top", "returns", None, "us_sp500_returns.parquet"),
        ("us_top", "fundamentals_q", None, "us_sp500_fundamentals_q.parquet"),
        ("us_top", "income_q", None, "us_sp500_income_q.parquet"),
        ("us_top", "income_annual", None, "us_sp500_income_annual.parquet"),
        ("us_top", "balance_q", None, "us_sp500_balance_q.parquet"),
        ("us_top", "balance_annual", None, "us_sp500_balance_annual.parquet"),
        ("us_top", "cashflow_q", None, "us_sp500_cashflow_q.parquet"),
        ("us_top", "cashflow_annual", None, "us_sp500_cashflow_annual.parquet"),
        ("us_top", "financials_ltm", None, "us_sp500_financials_ltm.parquet"),
        ("us_top", "valuation_history", ("valuationData",), "us_sp500_valuation_history.parquet"),
        ("us_top", "metrics", ("historical",), "us_sp500_metrics_historical.parquet"),
        ("us_top", "kpi", ("kpi",), "us_sp500_kpi.parquet"),
        ("us_top", "aaqs", None, "us_sp500_aaqs.parquet"),
        ("us_top", "margins", None, "us_sp500_margins.parquet"),
        ("us_top", "growth", None, "us_sp500_growth.parquet"),
        ("us_top", "dividends", None, "us_sp500_dividends.parquet"),
        ("us_top", "splits", None, "us_sp500_splits.parquet"),
        ("us_top", "shares_outstanding", None, "us_sp500_shares_outstanding.parquet"),
        ("us_top", "ownership", None, "us_sp500_ownership.parquet"),
        ("us_top", "risk_exposure", ("exposures",), "us_sp500_risk_exposure.parquet"),
        ("us_top", "insider_trades", None, "us_sp500_insider_trades.parquet"),
        ("us_top", "short_interest", None, "us_sp500_short_interest.parquet"),
        ("us_top", "short_volume", None, "us_sp500_short_volume.parquet"),
        ("us_top", "news_sentiment", None, "us_sp500_news_sentiment.parquet"),
        ("us_top", "insider_sentiment", None, "us_sp500_insider_sentiment.parquet"),
        ("us_top", "earnings_cal", None, "us_sp500_earnings_calendar.parquet"),
        ("idx_rest", "candles", None, "idx_rest_candles.parquet"),
        ("idx_rest", "ksei_investor_types", None, "idx_rest_ksei_investor_types.parquet"),
        ("sp500_exited", "candles", None, "sp500_exited_candles.parquet"),
        ("global_top5000", "candles", None, "global_top5000_candles.parquet"),
        ("global_top5000", "fundamentals_q", None, "global_top5000_fundamentals_q.parquet"),
    ]
    for tier, cat, ext_keys, pq_name in equity_specs:
        recs = _load_gz_dir_records(RAW_ROOT / tier / cat, extract_keys=ext_keys)
        if recs:
            n = _write_parquet_records(recs, PARQUET_ROOT / pq_name)
            summary["tables"][pq_name] = {"rows": n}

    macro_specs: list[tuple[str, str, Optional[tuple[str, ...]], bool, str]] = [
        ("macro", "id_food_prices", None, False, "id_food_prices.parquet"),
        ("macro", "id_ksei_investor_types", None, False, "id_ksei_investor_types_market.parquet"),
        ("macro", "commodity_hist", None, True, "commodities_daily.parquet"),
        ("macro", "fx_daily", None, False, "fx_daily.parquet"),
        ("macro", "gov_yields", None, False, "gov_yields.parquet"),
        ("macro", "sovereign_risk", None, False, "sovereign_risk.parquet"),
        ("macro", "ipo_listings", None, False, "us_ipo_listings.parquet"),
        ("macro", "ipo_history", None, False, "global_ipo_history.parquet"),
        ("macro", "sp500_history", None, False, "sp500_membership_history.parquet"),
        ("macro", "nasdaq_ndx", None, False, "ndx_membership_history.parquet"),
        ("macro", "macro_policy_rates", None, False, "macro_policy_rates.parquet"),
        ("macro_deep", "futures_curve_hist", None, True, "futures_curve_history.parquet"),
        ("macro_deep", "shipping_rates", None, False, "shipping_freight_rates.parquet"),
        ("macro_deep", "fred_obs", ("observations",), True, "macro_fred_observations.parquet"),
        ("macro_deep", "imf_obs", ("observations",), True, "macro_imf_observations.parquet"),
        ("macro_deep", "ecb_obs", ("observations",), True, "macro_ecb_observations.parquet"),
    ]
    for root_tier, cat, ext_keys, add_sym, pq_name in macro_specs:
        recs = _load_gz_dir_records(RAW_ROOT / root_tier / cat, extract_keys=ext_keys, add_symbol_col=add_sym)
        if recs:
            n = _write_parquet_records(recs, PARQUET_ROOT / pq_name)
            summary["tables"][pq_name] = {"rows": n}

    rfr_path = RAW_ROOT / "macro" / "risk_factor_returns" / "D_2000.json.gz"
    if rfr_path.exists():
        rfr_raw = json.loads(gzip.decompress(rfr_path.read_bytes()).decode("utf-8"))
        if isinstance(rfr_raw, list):
            n = _write_parquet_records(rfr_raw, PARQUET_ROOT / "risk_factor_returns.parquet")
            summary["tables"]["risk_factor_returns.parquet"] = {"rows": n}
        elif isinstance(rfr_raw, dict):
            flat_rows = []
            for k, v in rfr_raw.items():
                if isinstance(v, list):
                    for item in v:
                        if isinstance(item, dict):
                            flat_rows.append({"series": k, **item})
            if flat_rows:
                n = _write_parquet_records(flat_rows, PARQUET_ROOT / "risk_factor_returns.parquet")
                summary["tables"]["risk_factor_returns.parquet"] = {"rows": n}

    total_bytes = sum(f.stat().st_size for f in OUT_ROOT.rglob("*") if f.is_file())
    summary["disk_bytes"] = total_bytes
    summary["disk_mb"] = round(total_bytes / (1024 * 1024), 2)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[parquet] Consolidated {len(summary['tables'])} Parquet tables ({summary['disk_mb']} MB total) -> {SUMMARY_PATH}", flush=True)
    return summary


async def async_main(args: argparse.Namespace) -> None:
    token = load_api_key()
    store = CheckpointStore(CHECKPOINT_DB)
    stages = {s.strip().lower() for s in args.stage.split(",") if s.strip()}

    async with EulerpoolClient(
        token,
        store,
        concurrency=args.concurrency,
        min_remaining=args.min_remaining,
        min_free_gb=args.min_free_gb,
    ) as client:
        if "discover" in stages and not client.stop_requested:
            global_stocks = await ensure_global_equity_list(client)
            await discover_indonesia_top500(client, global_stocks)
            await discover_us_sp500_and_ipo(client)
        if "macro" in stages and not client.stop_requested:
            await harvest_macro(client)
        if "equities" in stages and not client.stop_requested:
            await harvest_equities(client, limit_tickers=args.limit_tickers)
        if "drain" in stages and not client.stop_requested:
            await harvest_drain(client)

    if "parquet" in stages:
        build_all_parquets(store)


def main() -> None:
    parser = argparse.ArgumentParser(description="Folium Terminal Eulerpool Forecasting Data Harvester")
    parser.add_argument(
        "--stage",
        default="discover,macro,equities,parquet",
        help="Comma-separated stages: discover,macro,equities,drain,parquet",
    )
    parser.add_argument("--concurrency", type=int, default=35, help="Max concurrent HTTP requests")
    parser.add_argument("--min-remaining", type=int, default=0, help="Stop threshold for remaining monthly credits")
    parser.add_argument("--min-free-gb", type=float, default=20.0, help="Minimum free disk GB safety floor")
    parser.add_argument("--limit-tickers", type=int, default=None, help="Limit per-universe equities (smoke testing)")
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
