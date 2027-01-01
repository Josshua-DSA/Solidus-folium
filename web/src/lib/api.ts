export type WsStatus = 'connected' | 'reconnecting' | 'offline';
export type Side = 'BUY' | 'SELL';
export type ModelTrack = 'production' | 'research';

export interface HealthStatus {
  status: string;
  service: string;
  api_version: string;
  mode: string;
  db_ok: boolean;
  price_rows: number;
  ticker_count: number;
  prod_model: string | null;
  prod_model_contract?: string | null;
  snapshot_available: boolean;
  jats_label: string;
  jats_open: boolean;
  clock_wib: string;
}

export interface OhlcvBar {
  date: string;
  ticker: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  log_return: number | null;
}

export interface IntradayBar {
  timestamp: string;
  ticker: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface Fundamentals {
  ticker: string;
  pe: number | null;
  pb: number | null;
  dividend_yield: number | null;
  roe: number | null;
  der: number | null;
  eps: number | null;
  market_cap: number | null;
  sector: string | null;
  last_updated: string | null;
}

export interface KseiFlowDelta {
  symbol: string;
  code: string;
  date: string;
  avail_date: string;
  sector: string | null;
  foreign_pct: number;
  foreign_inst_pct: number;
  local_inst_pct: number;
  local_retail_pct: number;
  foreign_d1m: number | null;
  foreign_d3m: number | null;
  foreign_inst_d1m: number | null;
  local_retail_d1m: number | null;
  smart_vs_retail_d3m: number | null;
}

export interface TechnicalSnapshot {
  rsi_14: number | null;
  macd: number | null;
  macd_signal: number | null;
  macd_hist: number | null;
  sma_5: number | null;
  sma_20: number | null;
  atr_14: number | null;
  bb_upper: number | null;
  bb_lower: number | null;
  vol_20d_ann: number | null;
}

export interface ResearchSignalRow {
  model_id: string;
  date: string;
  ticker: string;
  fold_id: number;
  p_loss: number;
  p_neutral: number;
  p_profit: number;
  alpha_z: number | null;
  confidence_1_5: number | null;
  top_drivers: string | null;
}

export interface TickerInspectData {
  ticker: string;
  ohlcv: OhlcvBar[];
  intraday: IntradayBar[];
  fundamentals: Fundamentals | null;
  ksei_history: KseiFlowDelta[];
  ml_probs: [number, number, number] | null;
  ml_model_id: string | null;
  ml_meta_confidence?: number | null;
  ml_uncertainty?: number | null;
  ml_contract?: string | null;
  technicals: TechnicalSnapshot;
  sma_5_series: (number | null)[];
  sma_20_series: (number | null)[];
  research_signal: ResearchSignalRow | null;
}

export interface SnapshotMeta {
  available: boolean;
  data_as_of: string | null;
  built_at_utc: string | null;
  idx_survivorship_note: string | null;
  active_research_model_id: string | null;
}

export interface ScreenerPitRow {
  symbol: string;
  market: string;
  in_idx500: boolean;
  sector: string | null;
  price_date: string;
  close_idr: number;
  adv20_idr: number | null;
  ret_20d: number | null;
  ret_60d: number | null;
  period: string | null;
  avail_date: string | null;
  avail_source: string | null;
  roe_ann: number | null;
  net_margin: number | null;
  debt_to_equity: number | null;
  rev_yoy: number | null;
  earn_yoy: number | null;
  ocf_to_net_income: number | null;
  earnings_yield_pit: number | null;
  ey_quarantined: boolean;
  foreign_d3m: number | null;
  smart_vs_retail_d3m: number | null;
  factor_rank_pct: number | null;
  currency_switched: boolean;
  detected_currency: string | null;
  revenue_quarantined: boolean;
  research_model_id: string | null;
  research_date: string | null;
  alpha_z: number | null;
  confidence_1_5: number | null;
  top_drivers: string | null;
}

export interface ScreenerResponse {
  available: boolean;
  data_as_of: string | null;
  active_research_model_id: string | null;
  rows: ScreenerPitRow[];
}

export interface ScannerSignal {
  ticker: string;
  signal: string;
  price_idr: number;
  score_pct: number;
  p_loss: number | null;
  p_neutral: number | null;
  p_profit: number | null;
  stop_loss_idr: number;
  take_profit_idr: number;
  rr_ratio: number;
  track: string;
  model_id: string | null;
  meta_confidence?: number | null;
  uncertainty?: number | null;
  model_contract?: string | null;
}

export interface MacroRegimeRow {
  date: string;
  avail_date: string;
  usdidr_mid: number | null;
  usdidr_ret_20d: number | null;
  eido_ret_20d: number | null;
  eido_flow_pct_20d: number | null;
  idx_etf_flow_pct_20d: number | null;
  brent_ret_20d: number | null;
  gld_ret_20d: number | null;
  pihps_trad_mom_21d: number | null;
  us_10y_2y_spread: number | null;
  regime_tag: string | null;
}

export interface PositionView {
  ticker: string;
  shares: number;
  lots: number;
  avg_price_idr: number;
  last_price_idr: number;
  market_value_idr: number;
  cost_basis_idr: number;
  unrealized_pnl_idr: number;
  unrealized_pnl_pct: number;
  weight_pct: number;
  sector: string;
}

export interface DriftAlert {
  severity: string;
  code: string;
  message: string;
}

export interface PortfolioSummary {
  account_id: string;
  mode: string;
  cash_idr: number;
  market_value_idr: number;
  nav_idr: number;
  initial_cash_idr: number;
  realized_pnl_idr: number;
  unrealized_pnl_idr: number;
  total_return_pct: number;
  drawdown_pct: number;
  positions: PositionView[];
  drift_alerts: DriftAlert[];
}

export interface FillRecord {
  fill_id: string;
  order_id: string;
  account_id: string;
  ticker: string;
  side: Side;
  quantity_shares: number;
  execution_price_sen: number;
  commission_sen: number;
  tax_sen: number;
  levy_sen: number;
  slippage_sen: number;
  executed_at: string;
}

export interface RiskAuditEvent {
  id: number;
  account_id: string;
  event_type: string;
  severity: string;
  ticker: string | null;
  metric_value: number | null;
  threshold: number | null;
  details_json: string;
  created_at: string;
}

export interface RiskStatus {
  kill_switch_active: boolean;
  drawdown_pct: number;
  max_drawdown_stop: number;
  daily_pnl_pct: number;
  daily_loss_limit: number;
  recent_events: RiskAuditEvent[];
}

export interface FoldMetrics {
  fold_id: number;
  start_date: string;
  end_date: string;
  n_bars: number;
  total_return_pct: number;
  max_drawdown_pct: number;
  sharpe: number;
  n_trades: number;
  win_rate: number;
}

export interface ArenaEntry {
  strategy_id: string;
  label: string;
  track: string;
  available: boolean;
  total_return_pct: number;
  cagr_pct: number;
  sharpe: number;
  sortino: number;
  max_drawdown_pct: number;
  win_rate: number;
  profit_factor: number;
  n_trades: number;
  folds: FoldMetrics[];
  notes: string;
  ulcer_index?: number;
  deflated_sharpe?: number;
}

export interface BacktestRequest {
  mode?: string;
  model_id?: string;
  threshold?: number;
  initial_capital_idr?: number;
  momentum_window?: number;
  position_pct?: number;
  commission_pct?: number;
  slippage_pct?: number;
}

export interface EquityPoint {
  date: string;
  equity_idr: number;
  drawdown_pct: number;
}

export interface BacktestTrade {
  date: string;
  ticker: string;
  side: string;
  shares: number;
  price_idr: number;
  pnl_idr: number | null;
}

export interface BacktestMetrics {
  total_return_pct: number;
  cagr_pct: number;
  sharpe_ratio: number;
  sortino_ratio: number;
  max_drawdown_pct: number;
  profit_factor: number | null;
  win_rate_pct: number;
  j_value: number;
  n_trades: number;
  ulcer_index?: number;
  pain_ratio?: number;
  deflated_sharpe?: number;
  blocked_illiquid?: number;
  blocked_ara_arb?: number;
}

export interface BacktestReport {
  strategy: string;
  metrics: BacktestMetrics;
  equity_curve: EquityPoint[];
  trades: BacktestTrade[];
  folds: FoldMetrics[];
  benchmark_curve: EquityPoint[];
}

export interface OrderPreviewRequest {
  ticker: string;
  side: Side;
  lots: number;
  price_idr: number;
  model_version_id: string | null;
}

export interface OrderPreviewResponse {
  verdict: string;
  reasons: string[];
  ticker: string;
  side: Side;
  quantity_shares: number;
  requested_price_idr: number;
  execution_price_idr: number;
  commission_idr: number;
  tax_idr: number;
  levy_idr: number;
  slippage_audit_idr: number;
  cash_impact_idr: number;
  post_trade_position_pct: number;
  post_trade_sector_pct: number;
  portfolio_var_95_pct: number | null;
  preview_token: string | null;
}

export interface ExecuteOrderRequest {
  ticker: string;
  side: Side;
  lots: number;
  price_idr: number;
  preview_token: string;
  idempotency_key: string;
  model_version_id: string | null;
}

export interface ModelVersion {
  version_id: string;
  model_type: string;
  version_num: number;
  track: ModelTrack;
  stage: string;
  runtime_format: string;
  opset_version: number;
  bundle_dir: string;
  manifest_sha256: string;
  artifact_sha256: string;
  feature_schema_hash: string;
  created_at: string;
  promoted_at: string | null;
  oos_f1_macro: number | null;
  oos_auc_ovr: number | null;
  oos_log_loss: number | null;
  description: string;
}

export interface SyncJobResponse {
  status: string;
  ticker?: string;
  synced_bars?: number;
  cached_bars?: number;
  message?: string;
  tickers?: number;
  min_date?: string | null;
  max_date?: string | null;
  snapshot_available?: boolean;
}

export type DomainEvent =
  | { type: 'PriceTick'; payload: { ticker: string; price_idr: number; timestamp: string } }
  | {
      type: 'OrderFilled';
      payload: {
        fill_id: string;
        order_id: string;
        ticker: string;
        side: Side;
        quantity_shares: number;
        execution_price_idr: number;
      };
    }
  | { type: 'PortfolioUpdated'; payload: { account_id: string; nav_idr: number; cash_idr: number } }
  | { type: 'RiskAlert'; payload: { severity: string; message: string } }
  | { type: 'SyncProgress'; payload: { ticker: string; done: number; total: number } }
  | { type: 'BacktestProgress'; payload: { pct: number; step: string } }
  | { type: 'Ping' };

export class ApiHttpError extends Error {
  status: number;
  body: unknown;

  constructor(status: number, message: string, body?: unknown) {
    super(message);
    this.name = 'ApiHttpError';
    this.status = status;
    this.body = body;
  }
}

export function getBearerToken(): string | null {
  try {
    const tok = window.localStorage.getItem('folium_token');
    return tok && tok.trim().length > 0 ? tok.trim() : null;
  } catch {
    return null;
  }
}

function buildAuthHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  const tok = getBearerToken();
  if (tok) {
    headers['Authorization'] = `Bearer ${tok}`;
  }
  return headers;
}

async function parseErrorMessage(res: Response): Promise<{ message: string; body: unknown }> {
  const text = await res.text().catch(() => '');
  if (!text) return { message: `HTTP ${res.status}`, body: null };
  try {
    const json = JSON.parse(text) as { error?: string };
    return {
      message: json.error ?? `HTTP ${res.status}`,
      body: json,
    };
  } catch {
    return { message: text, body: text };
  }
}

const DEFAULT_TIMEOUT_MS = 30_000;
const LONG_TIMEOUT_MS = 90_000;

function defaultTimeoutForUrl(url: string): number {
  if (url.startsWith('/api/v1/backtest') || url.startsWith('/api/v1/arena')) {
    return LONG_TIMEOUT_MS;
  }
  return DEFAULT_TIMEOUT_MS;
}

function combineSignals(
  callerSignal: AbortSignal | null | undefined,
  timeoutMs: number,
): { signal: AbortSignal; cleanup: () => void } {
  const timeoutSignal = AbortSignal.timeout(timeoutMs);
  if (!callerSignal) {
    return { signal: timeoutSignal, cleanup: () => {} };
  }
  if (typeof AbortSignal.any === 'function') {
    return { signal: AbortSignal.any([callerSignal, timeoutSignal]), cleanup: () => {} };
  }
  const controller = new AbortController();
  const onCallerAbort = () => controller.abort(callerSignal.reason);
  const onTimeoutAbort = () => controller.abort(timeoutSignal.reason);
  if (callerSignal.aborted) onCallerAbort();
  else callerSignal.addEventListener('abort', onCallerAbort, { once: true });
  if (timeoutSignal.aborted) onTimeoutAbort();
  else timeoutSignal.addEventListener('abort', onTimeoutAbort, { once: true });
  return {
    signal: controller.signal,
    cleanup: () => {
      callerSignal.removeEventListener('abort', onCallerAbort);
      timeoutSignal.removeEventListener('abort', onTimeoutAbort);
    },
  };
}

async function fetchJson<T>(
  url: string,
  init: RequestInit = {},
  timeoutMs = defaultTimeoutForUrl(url),
): Promise<T> {
  const { signal, cleanup } = combineSignals(init.signal, timeoutMs);
  try {
    const res = await fetch(url, {
      ...init,
      credentials: init.credentials ?? 'include',
      headers: buildAuthHeaders(init.headers as Record<string, string> | undefined),
      signal,
    });
    if (!res.ok) {
      const err = await parseErrorMessage(res);
      throw new ApiHttpError(res.status, err.message, err.body);
    }
    return (await res.json()) as T;
  } finally {
    cleanup();
  }
}

async function apiGet<T>(url: string, timeoutMs?: number): Promise<T> {
  return fetchJson<T>(url, {}, timeoutMs);
}

async function apiPost<T>(url: string, body: unknown = {}, timeoutMs?: number): Promise<T> {
  return fetchJson<T>(
    url,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    },
    timeoutMs,
  );
}

async function downloadAuthenticatedBlob(url: string, filename: string): Promise<void> {
  const res = await fetch(url, {
    credentials: 'include',
    headers: buildAuthHeaders(),
  });
  if (!res.ok) {
    const err = await parseErrorMessage(res);
    throw new ApiHttpError(res.status, err.message, err.body);
  }
  const blob = await res.blob();
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = objectUrl;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}

export function exportPortfolioCsvUrl(): string {
  return '/api/v1/portfolio/export.csv';
}

export function backtestReportHtmlUrl(mode?: string, modelId?: string): string {
  const params = new URLSearchParams();
  if (mode) params.set('mode', mode);
  if (modelId) params.set('model_id', modelId);
  const qs = params.toString();
  return qs ? `/api/v1/backtest/report.html?${qs}` : '/api/v1/backtest/report.html';
}

export async function downloadPortfolioCsv(): Promise<void> {
  await downloadAuthenticatedBlob(exportPortfolioCsvUrl(), 'folium_ledger.csv');
}

export async function downloadBacktestReportHtml(mode?: string, modelId?: string): Promise<void> {
  await downloadAuthenticatedBlob(backtestReportHtmlUrl(mode, modelId), 'folium_backtest_report.html');
}

export async function fetchHealth(): Promise<HealthStatus> {
  return apiGet<HealthStatus>('/health');
}

export async function fetchSnapshotMeta(): Promise<SnapshotMeta> {
  return apiGet<SnapshotMeta>('/api/v1/snapshot/meta');
}

export async function fetchMacro(days = 60): Promise<MacroRegimeRow[]> {
  const res = await apiGet<{ rows: MacroRegimeRow[] }>(`/api/v1/snapshot/macro?days=${days}`);
  return res.rows ?? [];
}

export async function fetchScreener(inIdx500 = true, limit = 100): Promise<ScreenerResponse> {
  return apiGet<ScreenerResponse>(`/api/v1/snapshot/screener?in_idx500=${inIdx500}&limit=${limit}`);
}

export async function fetchScannerSignals(limit = 60): Promise<ScannerSignal[]> {
  const res = await apiGet<{ signals: ScannerSignal[] }>(`/api/v1/scanner/signals?limit=${limit}`);
  return res.signals ?? [];
}

export async function fetchTickers(): Promise<string[]> {
  const res = await apiGet<{ tickers: string[] }>('/api/v1/data/tickers');
  return res.tickers ?? [];
}

export async function fetchInspect(symbol: string, limit = 1000): Promise<TickerInspectData> {
  return apiGet<TickerInspectData>(
    `/api/v1/data/inspect/${encodeURIComponent(symbol)}?limit=${limit}`,
  );
}

export async function fetchResearchTicker(symbol: string, limit = 120): Promise<ResearchSignalRow[]> {
  return apiGet<ResearchSignalRow[]>(
    `/api/v1/snapshot/research/${encodeURIComponent(symbol)}?limit=${limit}`,
  );
}

export async function fetchPortfolioSummary(): Promise<PortfolioSummary> {
  return apiGet<PortfolioSummary>('/api/v1/portfolio/summary');
}

export async function fetchPortfolioFills(limit = 50): Promise<FillRecord[]> {
  const res = await apiGet<{ fills: FillRecord[] }>(`/api/v1/portfolio/fills?limit=${limit}`);
  return res.fills ?? [];
}

export async function fetchRiskStatus(): Promise<RiskStatus> {
  return apiGet<RiskStatus>('/api/v1/risk/status');
}

export async function setKillSwitch(active: boolean, reason?: string): Promise<RiskStatus> {
  return apiPost<RiskStatus>('/api/v1/risk/kill-switch', { active, reason });
}

export async function fetchArena(): Promise<ArenaEntry[]> {
  const res = await apiGet<{ entries: ArenaEntry[] }>('/api/v1/arena', LONG_TIMEOUT_MS);
  return res.entries ?? [];
}

export async function triggerSync(ticker?: string): Promise<SyncJobResponse> {
  return apiPost<SyncJobResponse>('/api/v1/jobs/sync', ticker ? { ticker } : {});
}

export async function runBacktest(req: BacktestRequest = {}): Promise<BacktestReport> {
  return apiPost<BacktestReport>('/api/v1/backtest', req, LONG_TIMEOUT_MS);
}

export async function previewOrder(req: OrderPreviewRequest): Promise<OrderPreviewResponse> {
  return apiPost<OrderPreviewResponse>('/api/v1/orders/preview', req);
}

export async function executeOrder(req: ExecuteOrderRequest): Promise<FillRecord> {
  return apiPost<FillRecord>('/api/v1/orders', req);
}

export async function fetchModels(): Promise<ModelVersion[]> {
  const res = await apiGet<{ models: ModelVersion[] }>('/api/v1/models');
  return res.models ?? [];
}

export async function promoteModel(id: string): Promise<ModelVersion> {
  return apiPost<ModelVersion>(`/api/v1/models/${encodeURIComponent(id)}/promote`, {});
}

export async function archiveModel(id: string): Promise<ModelVersion> {
  return apiPost<ModelVersion>(`/api/v1/models/${encodeURIComponent(id)}/archive`, {});
}

export interface EventsWsHandle {
  reconnect: () => void;
  close: () => void;
}

export function connectEventsWs(
  onEvent: (ev: DomainEvent) => void,
  onStatus: (status: WsStatus) => void,
): EventsWsHandle {
  let ws: WebSocket | null = null;
  let timer: number | null = null;
  let attempt = 0;
  let disposed = false;

  const clearTimer = () => {
    if (timer !== null) {
      window.clearTimeout(timer);
      timer = null;
    }
  };

  const wsUrl = () => {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${proto}//${window.location.host}/ws/events`;
  };

  const scheduleReconnect = () => {
    if (disposed) return;
    clearTimer();
    const baseMs = Math.min(30000, 1000 * Math.pow(2, attempt));
    const jitterMs = Math.floor(Math.random() * 400);
    attempt = Math.min(attempt + 1, 6);
    onStatus(attempt >= 5 ? 'offline' : 'reconnecting');
    timer = window.setTimeout(() => {
      connect();
    }, baseMs + jitterMs);
  };

  const connect = () => {
    if (disposed) return;
    clearTimer();
    if (ws) {
      ws.onopen = null;
      ws.onmessage = null;
      ws.onerror = null;
      ws.onclose = null;
      try {
        ws.close();
      } catch {
        // ignore close error
      }
      ws = null;
    }

    onStatus(attempt === 0 ? 'reconnecting' : attempt >= 5 ? 'offline' : 'reconnecting');
    try {
      ws = new WebSocket(wsUrl());
    } catch {
      scheduleReconnect();
      return;
    }

    ws.onopen = () => {
      if (disposed) return;
      attempt = 0;
      onStatus('connected');
    };

    ws.onmessage = (msg) => {
      if (disposed) return;
      try {
        const parsed = JSON.parse(String(msg.data)) as DomainEvent;
        if (parsed && typeof parsed.type === 'string') {
          onEvent(parsed);
        }
      } catch {
        // ignore malformed frames
      }
    };

    ws.onerror = () => {
      // onclose handles backoff transition
    };

    ws.onclose = () => {
      ws = null;
      if (disposed) {
        onStatus('offline');
        return;
      }
      scheduleReconnect();
    };
  };

  connect();

  return {
    reconnect: () => {
      if (disposed) return;
      attempt = 0;
      connect();
    },
    close: () => {
      disposed = true;
      clearTimer();
      if (ws) {
        ws.onopen = null;
        ws.onmessage = null;
        ws.onerror = null;
        ws.onclose = null;
        try {
          ws.close();
        } catch {
          // ignore
        }
        ws = null;
      }
      onStatus('offline');
    },
  };
}
