<script lang="ts">
  import { onMount, tick } from 'svelte';
  import {
    createChart,
    CandlestickSeries,
    HistogramSeries,
    AreaSeries,
    LineSeries,
    type IChartApi,
    type Time,
  } from 'lightweight-charts';
  import {
    ApiHttpError,
    archiveModel,
    connectEventsWs,
    downloadBacktestReportHtml,
    downloadPortfolioCsv,
    executeOrder,
    fetchArena,
    fetchHealth,
    fetchInspect,
    fetchMacro,
    fetchModels,
    fetchPortfolioFills,
    fetchPortfolioSummary,
    fetchResearchTicker,
    fetchRiskStatus,
    fetchScannerSignals,
    fetchScreener,
    fetchSnapshotMeta,
    fetchTickers,
    previewOrder,
    promoteModel,
    runBacktest,
    setKillSwitch,
    triggerSync,
    type ArenaEntry,
    type BacktestReport,
    type DomainEvent,
    type EventsWsHandle,
    type FillRecord,
    type HealthStatus,
    type MacroRegimeRow,
    type ModelVersion,
    type OrderPreviewResponse,
    type PortfolioSummary,
    type ResearchSignalRow,
    type RiskStatus,
    type ScannerSignal,
    type ScreenerPitRow,
    type Side,
    type SnapshotMeta,
    type TickerInspectData,
    type WsStatus,
  } from './lib/api';

  type View = 'inspect' | 'scanner' | 'backtest' | 'portfolio';
  type Timeframe = '1M' | '3M' | '6M' | '1Y' | 'ALL';
  type ScannerMode = 'pit' | 'onnx';
  type KseiChartMode = 'spread3m' | 'flows1m';

  const VIEW_PATHS: Record<View, string> = {
    inspect: '/',
    scanner: '/scanner',
    backtest: '/backtest',
    portfolio: '/portfolio',
  };

  function pathToView(pathname: string): View {
    if (pathname.startsWith('/scanner')) return 'scanner';
    if (pathname.startsWith('/backtest')) return 'backtest';
    if (pathname.startsWith('/portfolio')) return 'portfolio';
    return 'inspect';
  }

  let activeView = $state<View>(pathToView(window.location.pathname));
  let wsStatus = $state<WsStatus>('offline');
  let wsHandle: EventsWsHandle | null = null;
  let liveNotice = $state('');

  let health = $state<HealthStatus | null>(null);
  let snapMeta = $state<SnapshotMeta>({
    available: false,
    data_as_of: null,
    built_at_utc: null,
    idx_survivorship_note: null,
    active_research_model_id: null,
  });
  let macroRows = $state<MacroRegimeRow[]>([]);
  let screenerRows = $state<ScreenerPitRow[]>([]);
  let onnxSignals = $state<ScannerSignal[]>([]);
  let tickers = $state<string[]>([]);
  let activeTicker = $state('BBCA.JK');
  let tickerSearch = $state('');
  let syncBusy = $state(false);
  let syncMsg = $state('');

  // Inspect state
  let timeframe = $state<Timeframe>('6M');
  let kseiMode = $state<KseiChartMode>('spread3m');
  let inspectData = $state<TickerInspectData | null>(null);
  let researchHistory = $state<ResearchSignalRow[]>([]);

  // Scanner state
  let scannerMode = $state<ScannerMode>('pit');
  let scannerLoading = $state(false);
  let scannerError = $state('');
  let inIdx500 = $state(true);
  let scannerFilter = $state('');
  let pitSortKey = $state<
    | 'symbol'
    | 'close_idr'
    | 'factor_rank_pct'
    | 'roe_ann'
    | 'rev_yoy'
    | 'smart_vs_retail_d3m'
    | 'earnings_yield_pit'
    | 'alpha_z'
  >('factor_rank_pct');
  let pitSortAsc = $state(false);
  let onnxSortKey = $state<'ticker' | 'signal' | 'price_idr' | 'score_pct' | 'p_profit' | 'track'>(
    'score_pct',
  );
  let onnxSortAsc = $state(false);

  // Order ticket state (fail-closed)
  let orderTicker = $state('BBCA.JK');
  let orderSide = $state<Side>('BUY');
  let orderLots = $state(1);
  let orderPrice = $state(9000);
  let orderModelId = $state<string | null>(null);
  let orderLockedResearch = $state(false);
  let orderPreview = $state<OrderPreviewResponse | null>(null);
  let orderMsg = $state('');
  let orderBusy = $state(false);

  // Backtest & Arena state
  let arenaEntries = $state<ArenaEntry[]>([]);
  let arenaLoading = $state(false);
  let arenaError = $state('');
  let arenaInFlight: Promise<void> | null = null;
  let btStrategyChoice = $state('momentum_20d');
  let btThreshold = $state(0.55);
  let btRunning = $state(false);
  let btDownloading = $state(false);
  let btError = $state('');
  let backtest = $state<BacktestReport | null>(null);

  // Portfolio, Risk & Models state
  let portfolio = $state<PortfolioSummary | null>(null);
  let portfolioLoading = $state(false);
  let fills = $state<FillRecord[]>([]);
  let riskStatus = $state<RiskStatus | null>(null);
  let models = $state<ModelVersion[]>([]);
  let ksConfirming = $state(false);
  let ksReason = $state('Manual operator toggle');
  let ksBusy = $state(false);
  let modelMsg = $state('');
  let modelError = $state('');
  let csvDownloading = $state(false);

  // DOM refs
  let chartContainer: HTMLDivElement | null = $state(null);
  let kseiContainer: HTMLDivElement | null = $state(null);
  let eqContainer: HTMLDivElement | null = $state(null);
  let ddContainer: HTMLDivElement | null = $state(null);
  let searchInput: HTMLInputElement | null = $state(null);

  let mainChart: IChartApi | null = null;
  let kseiChart: IChartApi | null = null;
  let eqChart: IChartApi | null = null;
  let ddChart: IChartApi | null = null;

  const currentMacro = $derived(macroRows.length > 0 ? macroRows[macroRows.length - 1] : null);
  const prodContract = $derived(formatContractBadge(health?.prod_model_contract));
  const inspectMlContract = $derived(formatContractBadge(inspectData?.ml_contract));

  const slicedInspect = $derived.by(() => {
    const bars = inspectData?.ohlcv ?? [];
    const s5 = inspectData?.sma_5_series ?? [];
    const s20 = inspectData?.sma_20_series ?? [];
    const countMap: Record<Timeframe, number> = {
      '1M': 22,
      '3M': 65,
      '6M': 130,
      '1Y': 252,
      ALL: bars.length,
    };
    const n = countMap[timeframe];
    const start = Math.max(0, bars.length - n);
    return {
      bars: bars.slice(start),
      sma5: s5.slice(start),
      sma20: s20.slice(start),
    };
  });

  const lastBar = $derived(
    inspectData?.ohlcv?.length ? inspectData.ohlcv[inspectData.ohlcv.length - 1] : null,
  );
  const currentKsei = $derived(
    inspectData?.ksei_history?.length
      ? inspectData.ksei_history[inspectData.ksei_history.length - 1]
      : null,
  );
  const activeResearch = $derived(
    inspectData?.research_signal ?? (researchHistory.length > 0 ? researchHistory[0] : null),
  );
  const parsedTopDrivers = $derived.by(() => {
    const raw = activeResearch?.top_drivers;
    if (!raw) return [] as string[];
    const trimmed = raw.trim();
    if (trimmed.startsWith('[')) {
      try {
        const arr = JSON.parse(trimmed);
        if (Array.isArray(arr)) {
          return arr.map((item) =>
            typeof item === 'string'
              ? item
              : typeof item === 'object' && item !== null
                ? `${item.feature ?? item.name ?? 'driver'}: ${item.value ?? item.shap ?? ''}`
                : String(item),
          );
        }
      } catch {
        // fallback to comma split
      }
    }
    return trimmed
      .split(/[;,]/)
      .map((s) => s.trim())
      .filter(Boolean)
      .slice(0, 6);
  });

  const filteredPitRows = $derived.by(() => {
    const q = scannerFilter.trim().toUpperCase();
    const list = q
      ? screenerRows.filter(
          (r) =>
            r.symbol.toUpperCase().includes(q) || (r.sector ?? '').toUpperCase().includes(q),
        )
      : [...screenerRows];

    const dir = pitSortAsc ? 1 : -1;
    list.sort((a, b) => {
      if (pitSortKey === 'symbol') {
        return a.symbol.localeCompare(b.symbol) * dir;
      }
      const va = a[pitSortKey] ?? -Infinity;
      const vb = b[pitSortKey] ?? -Infinity;
      return (va - vb) * dir;
    });
    return list;
  });

  const filteredOnnxSignals = $derived.by(() => {
    const q = scannerFilter.trim().toUpperCase();
    const list = q
      ? onnxSignals.filter(
          (s) => s.ticker.toUpperCase().includes(q) || s.signal.toUpperCase().includes(q),
        )
      : [...onnxSignals];

    const dir = onnxSortAsc ? 1 : -1;
    list.sort((a, b) => {
      if (onnxSortKey === 'ticker') return a.ticker.localeCompare(b.ticker) * dir;
      if (onnxSortKey === 'signal') return a.signal.localeCompare(b.signal) * dir;
      if (onnxSortKey === 'track') return a.track.localeCompare(b.track) * dir;
      const va = a[onnxSortKey] ?? -Infinity;
      const vb = b[onnxSortKey] ?? -Infinity;
      return (va - vb) * dir;
    });
    return list;
  });

  const orderLockReasons = $derived.by(() => {
    const reasons: string[] = [];
    if (orderLockedResearch) {
      reasons.push('Research-track signal/model selected (replay only, live execution blocked)');
    }
    if (riskStatus?.kill_switch_active) {
      reasons.push('Kill-Switch is ACTIVE (execution halted)');
    }
    if (wsStatus !== 'connected') {
      reasons.push(`WebSocket ${wsStatus.toUpperCase()} (fail-closed execution lock)`);
    }
    return reasons;
  });
  const orderSubmissionLocked = $derived(orderLockReasons.length > 0);

  const sectorExposures = $derived.by(() => {
    const positions = portfolio?.positions ?? [];
    const map = new Map<string, number>();
    for (const pos of positions) {
      const sec = pos.sector || 'Unclassified';
      map.set(sec, (map.get(sec) ?? 0) + pos.weight_pct);
    }
    return Array.from(map.entries())
      .map(([sector, weightPct]) => ({ sector, weightPct }))
      .sort((a, b) => b.weightPct - a.weightPct);
  });

  const btOptions = $derived.by(() => {
    const opts: Array<{ id: string; label: string; mode: string; modelId?: string }> = [
      { id: 'momentum_20d', label: 'Momentum 20D (Baseline)', mode: 'momentum' },
    ];
    if (health?.prod_model) {
      const prodId = health.prod_model;
      if (!opts.some((o) => o.id === prodId)) {
        const arenaProd = arenaEntries.find((a) => a.strategy_id === prodId);
        opts.push({
          id: prodId,
          label: arenaProd?.label ?? `${prodId} (Prod OOS)`,
          mode: 'oos_replay',
          modelId: prodId,
        });
      }
    }
    if (snapMeta.active_research_model_id) {
      const resId = snapMeta.active_research_model_id;
      if (!opts.some((o) => o.id === resId)) {
        opts.push({
          id: resId,
          label: `${resId} (Research OOS)`,
          mode: 'oos_replay',
          modelId: resId,
        });
      }
    }
    for (const a of arenaEntries) {
      if (!opts.some((o) => o.id === a.strategy_id)) {
        opts.push({
          id: a.strategy_id,
          label: a.label,
          mode: a.strategy_id === 'momentum_20d' ? 'momentum' : 'oos_replay',
          modelId: a.strategy_id === 'momentum_20d' ? undefined : a.strategy_id,
        });
      }
    }
    return opts;
  });

  const selectedBtOption = $derived(
    btOptions.find((o) => o.id === btStrategyChoice) ?? btOptions[0],
  );

  async function loadPublicAndAuth() {
    try {
      const [h, meta, mRows, scRes] = await Promise.all([
        fetchHealth(),
        fetchSnapshotMeta(),
        fetchMacro(30),
        fetchScreener(inIdx500, 100),
      ]);
      health = h;
      snapMeta = meta;
      macroRows = mRows;
      screenerRows = scRes.rows ?? [];
    } catch (e) {
      console.error('public snapshot load err', e);
    }

    try {
      const tList = await fetchTickers();
      tickers = tList;
      if (!tickers.includes(activeTicker) && tickers.length > 0) {
        activeTicker = tickers[0];
        orderTicker = tickers[0];
      }
    } catch {
      // Unauthenticated preview gracefully shows public snapshot
      return;
    }

    const tasks: Promise<unknown>[] = [
      loadInspect(activeTicker).catch(() => {}),
      loadPortfolioAndRisk().catch(() => {}),
      loadModels().catch(() => {}),
    ];
    if (activeView === 'backtest') {
      tasks.push(loadArena(false).catch(() => {}));
    }
    await Promise.all(tasks);
  }

  async function loadScreenerData() {
    try {
      const res = await fetchScreener(inIdx500, 100);
      screenerRows = res.rows ?? [];
    } catch {
      // ignore
    }
  }

  async function loadScannerOnnx() {
    scannerLoading = true;
    scannerError = '';
    try {
      onnxSignals = await fetchScannerSignals(60);
    } catch (e) {
      scannerError = e instanceof Error ? e.message : 'Failed to load Live ONNX signals';
    } finally {
      scannerLoading = false;
    }
  }

  async function loadInspect(symbol: string) {
    activeTicker = symbol;
    try {
      const [data, resRows] = await Promise.all([
        fetchInspect(symbol, 1000),
        fetchResearchTicker(symbol, 12).catch(() => [] as ResearchSignalRow[]),
      ]);
      inspectData = data;
      researchHistory = resRows;
      if (orderTicker.trim().toUpperCase() === symbol.toUpperCase()) {
        const bar = data.ohlcv[data.ohlcv.length - 1];
        if (bar) orderPrice = Math.round(bar.close);
        orderPreview = null;
      }
      await tick();
      renderMainChart();
      renderKseiChart();
    } catch {
      // ignore
    }
  }

  async function loadPortfolioAndRisk() {
    portfolioLoading = true;
    try {
      const [sum, fList, rStatus] = await Promise.all([
        fetchPortfolioSummary(),
        fetchPortfolioFills(40),
        fetchRiskStatus(),
      ]);
      portfolio = sum;
      fills = fList;
      riskStatus = rStatus;
    } finally {
      portfolioLoading = false;
    }
  }

  async function loadModels() {
    try {
      models = await fetchModels();
    } catch {
      // ignore
    }
  }

  async function loadArena(force = false): Promise<void> {
    if (arenaInFlight) {
      return arenaInFlight;
    }
    if (arenaEntries.length > 0 && !force) {
      return;
    }
    arenaLoading = true;
    arenaError = '';
    const task = (async () => {
      try {
        arenaEntries = await fetchArena();
      } catch (e) {
        arenaError = e instanceof Error ? e.message : 'Failed to load Walk-Forward Arena';
      } finally {
        arenaLoading = false;
        arenaInFlight = null;
      }
    })();
    arenaInFlight = task;
    return task;
  }

  async function handleSync() {
    syncBusy = true;
    syncMsg = 'Syncing…';
    try {
      const res = await triggerSync(activeTicker);
      syncMsg =
        res.status === 'synced'
          ? `Synced ${res.ticker ?? activeTicker} (${res.synced_bars ?? 0} bars)`
          : res.status === 'offline_cached'
            ? `Cached ${res.ticker ?? activeTicker} (${res.cached_bars ?? 0} bars)`
            : `Market OK (${res.tickers ?? 0} tickers)`;
      await loadInspect(activeTicker);
    } catch (e) {
      syncMsg = e instanceof Error ? e.message : 'Sync failed';
    } finally {
      syncBusy = false;
    }
  }

  async function handleRunBacktest() {
    btRunning = true;
    btError = '';
    try {
      const opt = selectedBtOption;
      const rep = await runBacktest({
        mode: opt.mode,
        model_id: opt.modelId,
        threshold: opt.mode === 'oos_replay' ? Number(btThreshold) : undefined,
      });
      backtest = rep;
      await tick();
      renderBacktestCharts();
    } catch (e) {
      btError = e instanceof Error ? e.message : 'Backtest failed';
    } finally {
      btRunning = false;
    }
  }

  async function handleDownloadHtmlReport() {
    btDownloading = true;
    btError = '';
    try {
      const opt = selectedBtOption;
      await downloadBacktestReportHtml(opt.mode, opt.modelId);
    } catch (e) {
      btError = e instanceof Error ? e.message : 'HTML report download failed';
    } finally {
      btDownloading = false;
    }
  }

  async function handleDownloadCsv() {
    csvDownloading = true;
    try {
      await downloadPortfolioCsv();
    } catch (e) {
      modelError = e instanceof Error ? e.message : 'CSV export failed';
    } finally {
      csvDownloading = false;
    }
  }

  async function handlePreviewOrder() {
    if (orderSubmissionLocked) {
      orderMsg = orderLockReasons.join(' · ');
      return;
    }
    orderBusy = true;
    orderMsg = '';
    try {
      const res = await previewOrder({
        ticker: orderTicker.trim().toUpperCase(),
        side: orderSide,
        lots: Number(orderLots),
        price_idr: Number(orderPrice),
        model_version_id: orderModelId,
      });
      orderPreview = res;
      orderMsg =
        res.verdict === 'APPROVED'
          ? 'APPROVED - ready to submit'
          : `REJECTED: ${(res.reasons ?? []).join('; ')}`;
    } catch (e) {
      orderPreview = null;
      orderMsg = e instanceof Error ? e.message : 'Preview failed';
    } finally {
      orderBusy = false;
    }
  }

  async function handleSubmitOrder() {
    if (!orderPreview?.preview_token || orderSubmissionLocked) return;
    orderBusy = true;
    try {
      const fill = await executeOrder({
        ticker: orderTicker.trim().toUpperCase(),
        side: orderSide,
        lots: Number(orderLots),
        price_idr: Number(orderPrice),
        preview_token: orderPreview.preview_token,
        idempotency_key: crypto.randomUUID(),
        model_version_id: orderModelId,
      });
      orderMsg = `FILLED ${fill.side} ${fill.ticker} ${fill.quantity_shares} sh @ Rp ${(fill.execution_price_sen / 100).toFixed(0)}`;
      orderPreview = null;
      await loadPortfolioAndRisk();
    } catch (e) {
      orderMsg = e instanceof Error ? e.message : 'Order execution failed';
    } finally {
      orderBusy = false;
    }
  }

  function selectPitRow(row: ScreenerPitRow) {
    orderTicker = row.symbol;
    orderPrice = Math.round(row.close_idr);
    orderPreview = null;
    if (row.research_model_id) {
      orderLockedResearch = true;
      orderModelId = row.research_model_id;
      orderMsg = `Research model ${row.research_model_id}: replay only`;
    } else {
      orderLockedResearch = false;
      orderModelId = null;
      orderMsg = '';
    }
  }

  function selectOnnxSignal(sig: ScannerSignal) {
    orderTicker = sig.ticker;
    orderPrice = Math.round(sig.price_idr);
    orderSide = sig.signal === 'SELL' ? 'SELL' : 'BUY';
    orderPreview = null;
    if (sig.track.toLowerCase().includes('research')) {
      orderLockedResearch = true;
      orderModelId = sig.model_id;
      orderMsg = `Research track (${sig.model_id ?? 'research'}): replay only`;
    } else {
      orderLockedResearch = false;
      orderModelId = sig.model_id;
      orderMsg = '';
    }
  }

  async function confirmKillSwitch() {
    if (!riskStatus) return;
    ksBusy = true;
    try {
      const nextActive = !riskStatus.kill_switch_active;
      riskStatus = await setKillSwitch(
        nextActive,
        ksReason.trim() || (nextActive ? 'Manual Web GUI halt' : 'Manual Web GUI resume'),
      );
      ksConfirming = false;
    } catch (e) {
      modelError = e instanceof Error ? e.message : 'Kill-switch toggle failed';
    } finally {
      ksBusy = false;
    }
  }

  async function refreshAfterModelChange() {
    const [nextModels, nextHealth] = await Promise.all([
      fetchModels(),
      fetchHealth().catch(() => health),
    ]);
    models = nextModels;
    health = nextHealth;
    arenaEntries = [];
    onnxSignals = [];
    if (activeView === 'backtest') {
      await loadArena(true);
    } else if (activeView === 'scanner' && scannerMode === 'onnx') {
      await loadScannerOnnx();
    }
  }

  async function handlePromoteModel(m: ModelVersion) {
    modelMsg = '';
    modelError = '';
    try {
      const updated = await promoteModel(m.version_id);
      modelMsg = `Promoted ${updated.version_id} to production`;
      await refreshAfterModelChange();
    } catch (e) {
      if (e instanceof ApiHttpError && e.status === 403) {
        modelError = `403 FORBIDDEN - ${e.message}`;
      } else {
        modelError = e instanceof Error ? e.message : 'Promote failed';
      }
    }
  }

  async function handleArchiveModel(m: ModelVersion) {
    modelMsg = '';
    modelError = '';
    try {
      const updated = await archiveModel(m.version_id);
      modelMsg = `Archived ${updated.version_id}`;
      await refreshAfterModelChange();
    } catch (e) {
      modelError = e instanceof Error ? e.message : 'Archive failed';
    }
  }

  function renderMainChart() {
    if (!chartContainer) return;
    if (mainChart) {
      mainChart.remove();
      mainChart = null;
    }
    const { bars, sma5, sma20 } = slicedInspect;
    if (!bars.length) return;

    const chart = createChart(chartContainer, {
      layout: {
        background: { color: '#121212' },
        textColor: '#B3B3B3',
      },
      grid: {
        vertLines: { color: '#282828' },
        horzLines: { color: '#282828' },
      },
      rightPriceScale: { borderColor: '#282828' },
      timeScale: { borderColor: '#282828' },
      width: Math.max(200, chartContainer.clientWidth),
      height: Math.max(250, chartContainer.clientHeight),
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: '#1DB954',
      downColor: '#E22134',
      borderUpColor: '#1DB954',
      borderDownColor: '#E22134',
      wickUpColor: '#1DB954',
      wickDownColor: '#E22134',
    });

    const sma5Series = chart.addSeries(LineSeries, {
      color: '#E8B84B',
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    const sma20Series = chart.addSeries(LineSeries, {
      color: '#B3B3B3',
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    const volSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: 'volume' },
      priceScaleId: '',
    });
    volSeries.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });

    candleSeries.setData(
      bars.map((b) => ({
        time: b.date as Time,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      })),
    );

    const s5Data: Array<{ time: Time; value: number }> = [];
    const s20Data: Array<{ time: Time; value: number }> = [];
    for (let i = 0; i < bars.length; i++) {
      const v5 = sma5[i];
      if (v5 !== null && v5 !== undefined && Number.isFinite(v5)) {
        s5Data.push({ time: bars[i].date as Time, value: v5 });
      }
      const v20 = sma20[i];
      if (v20 !== null && v20 !== undefined && Number.isFinite(v20)) {
        s20Data.push({ time: bars[i].date as Time, value: v20 });
      }
    }
    sma5Series.setData(s5Data);
    sma20Series.setData(s20Data);

    volSeries.setData(
      bars.map((b) => ({
        time: b.date as Time,
        value: b.volume,
        color: b.close >= b.open ? 'rgba(29,185,84,0.35)' : 'rgba(226,33,52,0.35)',
      })),
    );

    chart.timeScale().fitContent();
    mainChart = chart;
  }

  function renderKseiChart() {
    if (!kseiContainer) return;
    if (kseiChart) {
      kseiChart.remove();
      kseiChart = null;
    }
    const raw = inspectData?.ksei_history ?? [];
    if (!raw.length) return;

    // Deduplicate & sort strictly ascending by date for Lightweight Charts
    const byDate = new Map<string, (typeof raw)[number]>();
    for (const row of raw) {
      byDate.set(row.date, row);
    }
    const rows = Array.from(byDate.values())
      .sort((a, b) => a.date.localeCompare(b.date))
      .slice(-12);

    const chart = createChart(kseiContainer, {
      layout: {
        background: { color: '#181818' },
        textColor: '#B3B3B3',
      },
      grid: {
        vertLines: { color: '#242424' },
        horzLines: { color: '#242424' },
      },
      rightPriceScale: { borderColor: '#282828' },
      timeScale: { borderColor: '#282828' },
      width: Math.max(200, kseiContainer.clientWidth),
      height: 112,
    });

    if (kseiMode === 'spread3m') {
      const spreadSeries = chart.addSeries(HistogramSeries, {
        priceFormat: { type: 'price', precision: 2, minMove: 0.01 },
      });
      spreadSeries.setData(
        rows.map((r) => {
          const val = (r.smart_vs_retail_d3m ?? 0) * 100;
          return {
            time: r.date as Time,
            value: val,
            color: val >= 0 ? '#1DB954' : '#E22134',
          };
        }),
      );
    } else {
      const foreignSeries = chart.addSeries(HistogramSeries, {
        priceFormat: { type: 'price', precision: 2, minMove: 0.01 },
      });
      const retailSeries = chart.addSeries(HistogramSeries, {
        priceFormat: { type: 'price', precision: 2, minMove: 0.01 },
      });
      foreignSeries.setData(
        rows.map((r) => ({
          time: r.date as Time,
          value: (r.foreign_d1m ?? 0) * 100,
          color: '#1DB954',
        })),
      );
      retailSeries.setData(
        rows.map((r) => ({
          time: r.date as Time,
          value: (r.local_retail_d1m ?? 0) * 100,
          color: '#E8B84B',
        })),
      );
    }

    chart.timeScale().fitContent();
    kseiChart = chart;
  }

  function renderBacktestCharts() {
    if (!backtest?.equity_curve?.length) return;
    if (eqContainer) {
      if (eqChart) eqChart.remove();
      eqChart = createChart(eqContainer, {
        layout: { background: { color: '#121212' }, textColor: '#B3B3B3' },
        grid: { vertLines: { color: '#282828' }, horzLines: { color: '#282828' } },
        rightPriceScale: { borderColor: '#282828' },
        timeScale: { borderColor: '#282828' },
        width: Math.max(200, eqContainer.clientWidth),
        height: 240,
      });
      const ls = eqChart.addSeries(LineSeries, { color: '#1DB954', lineWidth: 2 });
      ls.setData(
        backtest.equity_curve.map((p) => ({ time: p.date as Time, value: p.equity_idr })),
      );
      if (backtest.benchmark_curve?.length) {
        const bs = eqChart.addSeries(LineSeries, {
          color: '#B3B3B3',
          lineWidth: 1,
          lineStyle: 2,
        });
        bs.setData(
          backtest.benchmark_curve.map((p) => ({ time: p.date as Time, value: p.equity_idr })),
        );
      }
      eqChart.timeScale().fitContent();
    }
    if (ddContainer) {
      if (ddChart) ddChart.remove();
      ddChart = createChart(ddContainer, {
        layout: { background: { color: '#121212' }, textColor: '#B3B3B3' },
        grid: { vertLines: { color: '#282828' }, horzLines: { color: '#282828' } },
        rightPriceScale: { borderColor: '#282828' },
        timeScale: { borderColor: '#282828' },
        width: Math.max(200, ddContainer.clientWidth),
        height: 150,
      });
      const area = ddChart.addSeries(AreaSeries, {
        lineColor: '#E22134',
        topColor: 'rgba(226,33,52,0.35)',
        bottomColor: 'rgba(226,33,52,0.02)',
      });
      area.setData(
        backtest.equity_curve.map((p) => ({ time: p.date as Time, value: p.drawdown_pct })),
      );
      ddChart.timeScale().fitContent();
    }
  }

  function handleWsEvent(ev: DomainEvent) {
    if (ev.type === 'RiskAlert') {
      liveNotice = `[${ev.payload.severity}] ${ev.payload.message}`;
      fetchRiskStatus()
        .then((r) => (riskStatus = r))
        .catch(() => {});
    } else if (ev.type === 'OrderFilled') {
      liveNotice = `FILLED ${ev.payload.side} ${ev.payload.ticker} ${ev.payload.quantity_shares} sh @ Rp ${ev.payload.execution_price_idr.toFixed(0)}`;
      loadPortfolioAndRisk().catch(() => {});
    } else if (ev.type === 'PortfolioUpdated') {
      loadPortfolioAndRisk().catch(() => {});
    } else if (ev.type === 'SyncProgress') {
      liveNotice = `Sync ${ev.payload.ticker} (${ev.payload.done}/${ev.payload.total})`;
    } else if (ev.type === 'PriceTick') {
      if (ev.payload.ticker === orderTicker.trim().toUpperCase()) {
        orderPrice = Math.round(ev.payload.price_idr);
      }
    }
  }

  function formatContractBadge(contract: string | null | undefined): string | null {
    if (!contract) return null;
    const c = contract.trim().toLowerCase();
    if (c === 'v2' || c === '2' || c === 'v2.0.0') return 'v2.0.0';
    if (c === 'v1' || c === '1' || c === 'v1.0.0') return 'v1.0.0';
    return contract;
  }

  function contractBadgeTone(contract: string | null | undefined, solid = false): string {
    const label = formatContractBadge(contract);
    if (label === 'v2.0.0') {
      return solid
        ? 'bg-[#1DB954] text-black'
        : 'bg-[#121212] border border-[#1DB954] text-[#1DB954]';
    }
    return solid
      ? 'bg-[#242424] text-[#B3B3B3] border border-[#535353]'
      : 'bg-[#242424] border border-[#535353] text-[#B3B3B3]';
  }

  function formatMetaConfidence(val: number | null | undefined): string {
    if (val === null || val === undefined || !Number.isFinite(val)) return '-';
    return `${(val * 100).toFixed(1)}%`;
  }

  function formatUncertainty(val: number | null | undefined): string {
    if (val === null || val === undefined || !Number.isFinite(val)) return '-';
    return val.toFixed(3);
  }

  function toPct(val: number | null | undefined): number {
    return (val ?? 0) * 100;
  }

  function deltaColor(pct: number): string {
    return pct >= 0 ? 'text-[#1DB954]' : 'text-[#E22134]';
  }

  function formatDeltaPct(pct: number | null | undefined, decimals = 2): string {
    if (pct === null || pct === undefined || !Number.isFinite(pct)) return '-';
    return `${pct >= 0 ? '+' : ''}${pct.toFixed(decimals)}%`;
  }

  function formatIdr(val: number | null | undefined): string {
    if (val === null || val === undefined || !Number.isFinite(val)) return '-';
    return `Rp ${val.toLocaleString('en-US', { maximumFractionDigits: 0 })}`;
  }

  function togglePitSort(col: typeof pitSortKey) {
    if (pitSortKey === col) {
      pitSortAsc = !pitSortAsc;
    } else {
      pitSortKey = col;
      pitSortAsc = col === 'symbol';
    }
  }

  function toggleOnnxSort(col: typeof onnxSortKey) {
    if (onnxSortKey === col) {
      onnxSortAsc = !onnxSortAsc;
    } else {
      onnxSortKey = col;
      onnxSortAsc = col === 'ticker' || col === 'signal' || col === 'track';
    }
  }

  function switchView(view: View, pushHistory = true) {
    activeView = view;
    if (pushHistory && window.location.pathname !== VIEW_PATHS[view]) {
      window.history.pushState({ view }, '', VIEW_PATHS[view]);
    }
    if (view === 'inspect') {
      tick().then(() => {
        renderMainChart();
        renderKseiChart();
      });
    } else if (view === 'scanner') {
      loadScreenerData();
    } else if (view === 'backtest') {
      loadArena(false);
      if (models.length === 0) {
        loadModels();
      }
      if (backtest) tick().then(renderBacktestCharts);
    } else if (view === 'portfolio') {
      loadPortfolioAndRisk().catch(() => {});
      loadModels();
    }
  }

  function switchTimeframe(tf: Timeframe) {
    timeframe = tf;
    tick().then(renderMainChart);
  }

  function switchKseiMode(mode: KseiChartMode) {
    kseiMode = mode;
    tick().then(renderKseiChart);
  }

  onMount(() => {
    loadPublicAndAuth();
    wsHandle = connectEventsWs(handleWsEvent, (s) => {
      wsStatus = s;
    });

    const onResize = () => {
      if (mainChart && chartContainer) {
        mainChart.resize(
          Math.max(200, chartContainer.clientWidth),
          Math.max(250, chartContainer.clientHeight),
        );
      }
      if (kseiChart && kseiContainer) {
        kseiChart.resize(Math.max(200, kseiContainer.clientWidth), 112);
      }
      if (eqChart && eqContainer) {
        eqChart.resize(Math.max(200, eqContainer.clientWidth), 240);
      }
      if (ddChart && ddContainer) {
        ddChart.resize(Math.max(200, ddContainer.clientWidth), 150);
      }
    };

    const onPopState = () => {
      switchView(pathToView(window.location.pathname), false);
    };

    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target;
      if (
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        event.ctrlKey ||
        event.metaKey ||
        event.altKey
      ) {
        return;
      }
      if (event.key === '1') switchView('inspect');
      else if (event.key === '2') switchView('scanner');
      else if (event.key === '3') switchView('backtest');
      else if (event.key === '4') switchView('portfolio');
      else if (event.key === '/') {
        event.preventDefault();
        searchInput?.focus();
      }
    };

    window.addEventListener('resize', onResize);
    window.addEventListener('popstate', onPopState);
    window.addEventListener('keydown', onKeyDown);

    return () => {
      wsHandle?.close();
      mainChart?.remove();
      kseiChart?.remove();
      eqChart?.remove();
      ddChart?.remove();
      window.removeEventListener('resize', onResize);
      window.removeEventListener('popstate', onPopState);
      window.removeEventListener('keydown', onKeyDown);
    };
  });
</script>

<div class="flex flex-col h-[100dvh] bg-[#121212] text-white overflow-hidden">
  <!-- 42px Persistent Command Topbar -->
  <header class="h-[42px] shrink-0 flex items-center justify-between px-3 bg-[#181818] border-b border-[#282828] gap-2">
    <div class="flex items-center gap-3 min-w-0">
      <div class="flex items-center gap-1.5 shrink-0">
        <span class="inline-block w-2.5 h-2.5 rounded-full bg-[#1DB954]"></span>
        <span class="font-bold tracking-wider text-sm text-[#1DB954] mono">FOLIUM</span>
        <span class="px-1.5 py-0.5 text-[10px] mono rounded-[2px] bg-[#242424] text-[#B3B3B3] border border-[#282828]">
          {health?.mode ?? 'PAPER'}
        </span>
      </div>

      <nav class="flex items-center gap-1 overflow-x-auto">
        {#each [['inspect', '1 Inspect'], ['scanner', '2 Scanner'], ['backtest', '3 Backtest'], ['portfolio', '4 Portfolio']] as [id, label]}
          <button
            class="px-2.5 py-1 text-xs rounded-[2px] cursor-pointer transition-colors whitespace-nowrap {activeView === id
              ? 'bg-[#1DB954] text-black font-semibold'
              : 'text-[#B3B3B3] hover:text-white hover:bg-[#242424]'}"
            onclick={() => switchView(id as View)}
          >
            {label}
          </button>
        {/each}
      </nav>
    </div>

    <div class="flex items-center gap-2.5 text-xs mono shrink-0">
      <form
        onsubmit={(e) => {
          e.preventDefault();
          const t = tickerSearch.trim().toUpperCase();
          if (t) {
            const sym = t.endsWith('.JK') ? t : `${t}.JK`;
            switchView('inspect');
            loadInspect(sym);
            tickerSearch = '';
          }
        }}
      >
        <input
          bind:this={searchInput}
          bind:value={tickerSearch}
          placeholder="/ Jump ticker (BBCA)"
          class="bg-[#121212] border border-[#282828] rounded-[2px] px-2 py-0.5 text-xs text-white placeholder-[#9A9A9A] w-36 md:w-44 focus:border-[#535353]"
        />
      </form>

      <button
        class="px-2 py-0.5 text-[11px] rounded-[2px] border border-[#535353] text-[#B3B3B3] hover:text-white hover:bg-[#242424] cursor-pointer disabled:opacity-50"
        disabled={syncBusy}
        onclick={handleSync}
        title="Trigger market data sync (POST /api/v1/jobs/sync)"
      >
        {syncBusy ? 'SYNCING…' : 'SYNC'}
      </button>

      {#if riskStatus?.kill_switch_active}
        <button
          class="px-2 py-0.5 text-[10px] font-bold rounded-[2px] bg-[#E22134] text-white cursor-pointer"
          onclick={() => switchView('portfolio')}
        >
          KILL-SWITCH ACTIVE
        </button>
      {/if}

      <button
        class="flex items-center gap-1.5 px-2 py-0.5 rounded-[2px] border border-[#282828] bg-[#121212] text-[11px] cursor-pointer"
        onclick={() => wsStatus !== 'connected' && wsHandle?.reconnect()}
        title={wsStatus === 'connected' ? 'WebSocket Live' : 'Click to reconnect WebSocket'}
      >
        <span
          class="inline-block w-2 h-2 rounded-full {wsStatus === 'connected'
            ? 'bg-[#1DB954]'
            : wsStatus === 'reconnecting'
              ? 'bg-[#E8B84B]'
              : 'bg-[#E22134]'}"
        ></span>
        <span
          class={wsStatus === 'connected'
            ? 'text-[#1DB954]'
            : wsStatus === 'reconnecting'
              ? 'text-[#E8B84B]'
              : 'text-[#E22134]'}
        >
          {wsStatus === 'connected' ? 'LIVE' : wsStatus === 'reconnecting' ? 'RECONNECTING' : 'OFFLINE'}
        </span>
      </button>

      {#if health}
        <span class="hidden lg:flex items-center gap-1.5 text-[#B3B3B3]">
          <span class="inline-block w-2 h-2 rounded-full {health.jats_open ? 'bg-[#1DB954]' : 'bg-[#727272]'}"></span>
          {health.jats_label}
        </span>
        <span class="hidden xl:inline text-[#9A9A9A]">{health.clock_wib}</span>
      {/if}
    </div>
  </header>

  <!-- 26px Ticker & Regime Tape -->
  <div class="h-[26px] shrink-0 flex items-center justify-between gap-4 px-3 bg-[#121212] border-b border-[#282828] text-[11px] mono overflow-x-auto whitespace-nowrap">
    <div class="flex items-center gap-4">
      {#if currentMacro}
        <span class="text-[#9A9A9A]">
          USD/IDR <span class="text-[#B3B3B3]">{currentMacro.usdidr_mid?.toFixed(0) ?? '-'}</span>
        </span>
        <span class="px-1.5 py-0.5 rounded-[2px] bg-[#E8B84B] text-[#121212] font-semibold">
          REGIME {currentMacro.regime_tag ?? 'NEUTRAL'}
        </span>
      {/if}
      {#if health?.prod_model}
        <span class="inline-flex items-center gap-1.5 px-1.5 py-0.5 rounded-[2px] bg-[#181818] border border-[#282828] text-[10px]">
          <span class="text-[#9A9A9A]">PROD</span>
          <span class="text-white font-semibold">{health.prod_model}</span>
          {#if prodContract}
            <span class="px-1 rounded-[2px] font-bold {contractBadgeTone(health.prod_model_contract, true)}">
              {prodContract}
            </span>
          {/if}
        </span>
      {:else if health}
        <span class="inline-flex items-center gap-1.5 px-1.5 py-0.5 rounded-[2px] bg-[#181818] border border-[#282828] text-[10px]">
          <span class="text-[#9A9A9A]">PROD</span>
          <span class="text-[#9A9A9A]">NONE</span>
        </span>
      {/if}
      {#each screenerRows.slice(0, 6) as r}
        <button
          class="cursor-pointer hover:underline"
          onclick={() => {
            switchView('inspect');
            loadInspect(r.symbol);
          }}
        >
          <span class="text-white font-semibold">{r.symbol}</span>
          <span class="text-[#B3B3B3] ml-1">{r.close_idr?.toFixed(0)}</span>
          <span class="ml-1 {deltaColor(toPct(r.ret_20d))}">
            {formatDeltaPct(r.ret_20d != null ? r.ret_20d * 100 : null, 1)}
          </span>
        </button>
      {/each}
    </div>
    {#if liveNotice || syncMsg}
      <span class="text-[#B3B3B3] truncate max-w-xs">{liveNotice || syncMsg}</span>
    {/if}
  </div>

  <!-- Main Workspace -->
  <main class="flex-1 min-h-0 overflow-hidden">
    {#if activeView === 'inspect'}
      <div class="grid grid-cols-1 lg:grid-cols-12 h-full overflow-y-auto lg:overflow-hidden">
        <!-- Left 8 cols: Candlestick + SMA overlays + KSEI 12M Histogram -->
        <section class="lg:col-span-8 xl:col-span-9 flex flex-col border-b lg:border-b-0 lg:border-r border-[#282828] min-h-[460px] lg:min-h-0">
          <div class="px-3 py-2 bg-[#181818] border-b border-[#282828] flex flex-wrap items-center justify-between gap-2">
            <div class="mono text-sm flex items-center gap-2.5 flex-wrap">
              <select
                aria-label="Select ticker"
                class="bg-[#121212] border border-[#535353] rounded-[2px] px-2 py-0.5 text-xs font-bold text-white"
                value={activeTicker}
                onchange={(e) => loadInspect((e.currentTarget as HTMLSelectElement).value)}
              >
                {#if tickers.length === 0}
                  <option value={activeTicker}>{activeTicker}</option>
                {:else}
                  {#each tickers as tk}
                    <option value={tk}>{tk}</option>
                  {/each}
                {/if}
              </select>

              {#if lastBar}
                <span class="text-[#FFFFFF] font-semibold">{formatIdr(lastBar.close)}</span>
                <span class="text-[11px] text-[#9A9A9A]">O {lastBar.open.toFixed(0)} H {lastBar.high.toFixed(0)} L {lastBar.low.toFixed(0)}</span>
              {/if}

              <span class="text-[11px] text-[#E8B84B]">SMA5</span>
              <span class="text-[11px] text-[#B3B3B3]">SMA20</span>

              {#if inspectData?.ml_model_id}
                <span class="px-1.5 py-0.5 text-[10px] rounded-[2px] bg-[#1DB954] text-black font-semibold">
                  LIVE {inspectData.ml_model_id}{inspectMlContract ? ` · ${inspectMlContract}` : ''}
                </span>
              {/if}
            </div>

            <div class="flex items-center gap-2">
              <div class="flex items-center bg-[#121212] border border-[#282828] rounded-[2px] p-0.5 mono text-[11px]">
                {#each ['1M', '3M', '6M', '1Y', 'ALL'] as tf}
                  <button
                    class="px-2 py-0.5 rounded-[2px] cursor-pointer {timeframe === tf
                      ? 'bg-[#1DB954] text-black font-semibold'
                      : 'text-[#B3B3B3] hover:text-white'}"
                    onclick={() => switchTimeframe(tf as Timeframe)}
                  >
                    {tf}
                  </button>
                {/each}
              </div>

              <span class="px-1.5 py-0.5 text-[10px] mono rounded-[2px] bg-[#E8B84B] text-[#121212] font-semibold">
                RESEARCH AS-OF {snapMeta.data_as_of ?? 'N/A'}
              </span>
            </div>
          </div>

          <div class="flex-1 min-h-[260px]" bind:this={chartContainer}></div>

          <!-- KSEI 12M Ownership Delta Histogram -->
          <div class="bg-[#181818] border-t border-[#282828] shrink-0">
            <div class="px-3 py-1.5 border-b border-[#242424] mono text-[11px] flex flex-wrap items-center justify-between gap-2">
              <div class="flex items-center gap-3">
                <span class="text-white font-semibold uppercase tracking-wider">KSEI 12M Ownership Delta</span>
                <div class="flex items-center gap-1 bg-[#121212] border border-[#282828] rounded-[2px] p-0.5 text-[10px]">
                  <button
                    class="px-1.5 py-0.5 rounded-[2px] cursor-pointer {kseiMode === 'spread3m'
                      ? 'bg-[#242424] text-[#1DB954] font-semibold'
                      : 'text-[#9A9A9A] hover:text-white'}"
                    onclick={() => switchKseiMode('spread3m')}
                  >
                    Smart vs Retail 3M
                  </button>
                  <button
                    class="px-1.5 py-0.5 rounded-[2px] cursor-pointer {kseiMode === 'flows1m'
                      ? 'bg-[#242424] text-[#1DB954] font-semibold'
                      : 'text-[#9A9A9A] hover:text-white'}"
                    onclick={() => switchKseiMode('flows1m')}
                  >
                    Foreign vs Retail 1M
                  </button>
                </div>
              </div>

              {#if currentKsei}
                <div class="flex flex-wrap items-center gap-3 text-[11px]">
                  <span class="text-[#9A9A9A]">PIT {currentKsei.avail_date}</span>
                  <span class="text-[#B3B3B3]">FOREIGN {(currentKsei.foreign_pct * 100).toFixed(2)}%</span>
                  <span class="text-[#B3B3B3]">RETAIL {(currentKsei.local_retail_pct * 100).toFixed(2)}%</span>
                  <span class="font-semibold {deltaColor((currentKsei.smart_vs_retail_d3m ?? 0) * 100)}">
                    3M SPREAD {formatDeltaPct((currentKsei.smart_vs_retail_d3m ?? 0) * 100, 2)}
                  </span>
                </div>
              {:else}
                <span class="text-[#9A9A9A]">No KSEI snapshot rows for {activeTicker}</span>
              {/if}
            </div>
            {#if inspectData?.ksei_history?.length}
              <div class="h-[112px] w-full" bind:this={kseiContainer}></div>
            {:else}
              <div class="h-[54px] flex items-center px-3 text-xs mono text-[#9A9A9A]">
                No KSEI 12M history available for {activeTicker}.
              </div>
            {/if}
          </div>
        </section>

        <!-- Right 4 cols: Technicals, ONNX Probs, Research Attribution, Fundamentals & Watchlist -->
        <aside class="lg:col-span-4 xl:col-span-3 flex flex-col min-h-0 bg-[#181818] overflow-y-auto">
          <!-- Technicals Grid -->
          <div class="p-3 border-b border-[#282828]">
            <div class="flex items-center justify-between mb-2">
              <h2 class="text-[11px] uppercase tracking-wider text-[#9A9A9A] font-semibold">Technicals</h2>
              <span class="text-[10px] mono text-[#9A9A9A]">{activeTicker}</span>
            </div>
            {#if inspectData?.technicals}
              <div class="grid grid-cols-2 gap-x-3 gap-y-1.5 text-xs mono">
                <div class="flex justify-between">
                  <span class="text-[#9A9A9A]">RSI 14</span>
                  <span
                    class={inspectData.technicals.rsi_14 == null
                      ? 'text-[#9A9A9A]'
                      : inspectData.technicals.rsi_14 >= 70
                        ? 'text-[#E22134]'
                        : inspectData.technicals.rsi_14 <= 30
                          ? 'text-[#1DB954]'
                          : 'text-white'}
                  >
                    {inspectData.technicals.rsi_14?.toFixed(1) ?? '-'}
                  </span>
                </div>
                <div class="flex justify-between">
                  <span class="text-[#9A9A9A]">Vol 20D</span>
                  <span class="text-[#B3B3B3]">
                    {inspectData.technicals.vol_20d_ann != null
                      ? `${inspectData.technicals.vol_20d_ann.toFixed(1)}%`
                      : '-'}
                  </span>
                </div>
                <div class="flex justify-between">
                  <span class="text-[#9A9A9A]">MACD</span>
                  <span class="text-[#B3B3B3]">{inspectData.technicals.macd?.toFixed(1) ?? '-'}</span>
                </div>
                <div class="flex justify-between">
                  <span class="text-[#9A9A9A]">MACD Sig</span>
                  <span class="text-[#B3B3B3]">{inspectData.technicals.macd_signal?.toFixed(1) ?? '-'}</span>
                </div>
                <div class="flex justify-between">
                  <span class="text-[#9A9A9A]">MACD Hist</span>
                  <span class={deltaColor(inspectData.technicals.macd_hist ?? 0)}>
                    {inspectData.technicals.macd_hist?.toFixed(1) ?? '-'}
                  </span>
                </div>
                <div class="flex justify-between">
                  <span class="text-[#9A9A9A]">ATR 14</span>
                  <span class="text-[#B3B3B3]">{inspectData.technicals.atr_14?.toFixed(0) ?? '-'}</span>
                </div>
                <div class="flex justify-between">
                  <span class="text-[#E8B84B]">SMA 5</span>
                  <span class="text-white">{inspectData.technicals.sma_5?.toFixed(0) ?? '-'}</span>
                </div>
                <div class="flex justify-between">
                  <span class="text-[#B3B3B3]">SMA 20</span>
                  <span class="text-white">{inspectData.technicals.sma_20?.toFixed(0) ?? '-'}</span>
                </div>
                <div class="flex justify-between">
                  <span class="text-[#9A9A9A]">BB Upper</span>
                  <span class="text-[#B3B3B3]">{inspectData.technicals.bb_upper?.toFixed(0) ?? '-'}</span>
                </div>
                <div class="flex justify-between">
                  <span class="text-[#9A9A9A]">BB Lower</span>
                  <span class="text-[#B3B3B3]">{inspectData.technicals.bb_lower?.toFixed(0) ?? '-'}</span>
                </div>
              </div>
            {/if}
          </div>

          <!-- ONNX Probability Bars -->
          <div class="p-3 border-b border-[#282828]">
            <div class="flex items-center justify-between gap-2 mb-2">
              <h2 class="text-[11px] uppercase tracking-wider text-[#9A9A9A] font-semibold shrink-0">Production ONNX (5D)</h2>
              <div class="flex items-center gap-1.5 min-w-0">
                {#if inspectMlContract}
                  <span class="px-1 py-0.5 text-[10px] mono font-semibold rounded-[2px] shrink-0 {contractBadgeTone(inspectData?.ml_contract)}">
                    {inspectMlContract}
                  </span>
                {/if}
                <span class="text-[10px] mono text-[#1DB954] truncate" title={inspectData?.ml_model_id ?? 'NONE'}>
                  {inspectData?.ml_model_id ?? 'NONE'}
                </span>
              </div>
            </div>
            {#if inspectData?.ml_probs}
              <div class="space-y-2 text-xs mono">
                <div>
                  <div class="flex justify-between mb-0.5">
                    <span class="text-[#1DB954]">PROFIT</span>
                    <span class="text-white">{(inspectData.ml_probs[2] * 100).toFixed(1)}%</span>
                  </div>
                  <div class="h-1.5 bg-[#121212] rounded-[2px] overflow-hidden">
                    <div class="h-full bg-[#1DB954]" style="width: {(inspectData.ml_probs[2] * 100).toFixed(1)}%"></div>
                  </div>
                </div>
                <div>
                  <div class="flex justify-between mb-0.5">
                    <span class="text-[#B3B3B3]">NEUTRAL</span>
                    <span class="text-[#B3B3B3]">{(inspectData.ml_probs[1] * 100).toFixed(1)}%</span>
                  </div>
                  <div class="h-1.5 bg-[#121212] rounded-[2px] overflow-hidden">
                    <div class="h-full bg-[#727272]" style="width: {(inspectData.ml_probs[1] * 100).toFixed(1)}%"></div>
                  </div>
                </div>
                <div>
                  <div class="flex justify-between mb-0.5">
                    <span class="text-[#E22134]">LOSS</span>
                    <span class="text-white">{(inspectData.ml_probs[0] * 100).toFixed(1)}%</span>
                  </div>
                  <div class="h-1.5 bg-[#121212] rounded-[2px] overflow-hidden">
                    <div class="h-full bg-[#E22134]" style="width: {(inspectData.ml_probs[0] * 100).toFixed(1)}%"></div>
                  </div>
                </div>
                {#if inspectData.ml_meta_confidence != null || inspectData.ml_uncertainty != null}
                  <div class="grid grid-cols-2 gap-2 pt-2 border-t border-[#242424]">
                    <div class="bg-[#121212] border border-[#282828] px-2 py-1 rounded-[2px]">
                      <div class="text-[10px] text-[#9A9A9A]">MC%</div>
                      <div class="text-white font-semibold">{formatMetaConfidence(inspectData.ml_meta_confidence)}</div>
                    </div>
                    <div class="bg-[#121212] border border-[#282828] px-2 py-1 rounded-[2px]">
                      <div class="text-[10px] text-[#9A9A9A]">Unc</div>
                      <div class="text-[#B3B3B3] font-semibold">{formatUncertainty(inspectData.ml_uncertainty)}</div>
                    </div>
                  </div>
                {/if}
              </div>
            {:else}
              <p class="text-xs text-[#9A9A9A] mono">No verified production ONNX artifact loaded.</p>
            {/if}
          </div>

          <!-- Research Attribution Card -->
          <div class="p-3 border-b border-[#282828]">
            <div class="flex items-center justify-between mb-2">
              <h2 class="text-[11px] uppercase tracking-wider text-[#9A9A9A] font-semibold">Research Attribution</h2>
              {#if activeResearch}
                <span class="px-1.5 py-0.5 text-[10px] mono font-bold rounded-[2px] bg-[#E8B84B] text-[#121212]">
                  RESEARCH ONLY
                </span>
              {/if}
            </div>
            {#if activeResearch}
              <div class="p-2.5 bg-[#121212] border border-[#282828] rounded-[2px] text-xs mono space-y-2">
                <div class="flex justify-between">
                  <span class="text-[#9A9A9A]">Model</span>
                  <span class="text-white truncate max-w-[160px]" title={activeResearch.model_id}>{activeResearch.model_id}</span>
                </div>
                <div class="flex justify-between">
                  <span class="text-[#9A9A9A]">Alpha Z</span>
                  <span class={deltaColor(activeResearch.alpha_z ?? 0)}>
                    {activeResearch.alpha_z != null ? activeResearch.alpha_z.toFixed(2) : '-'}
                  </span>
                </div>
                <div class="flex justify-between items-center">
                  <span class="text-[#9A9A9A]">Confidence</span>
                  <div class="flex items-center gap-1">
                    {#each [1, 2, 3, 4, 5] as pip}
                      <span
                        class="inline-block w-2.5 h-2 rounded-[1px] {(activeResearch.confidence_1_5 ?? 0) >= pip
                          ? 'bg-[#E8B84B]'
                          : 'bg-[#282828]'}"
                      ></span>
                    {/each}
                    <span class="ml-1 text-[#B3B3B3]">{activeResearch.confidence_1_5 ?? 0}/5</span>
                  </div>
                </div>
                {#if parsedTopDrivers.length > 0}
                  <div class="pt-1 border-t border-[#242424]">
                    <div class="text-[10px] text-[#9A9A9A] mb-1">TOP DRIVERS</div>
                    <div class="flex flex-wrap gap-1">
                      {#each parsedTopDrivers as drv}
                        <span class="px-1.5 py-0.5 text-[10px] rounded-[2px] bg-[#242424] text-[#B3B3B3] border border-[#282828]">
                          {drv}
                        </span>
                      {/each}
                    </div>
                  </div>
                {/if}
              </div>
            {:else}
              <p class="text-xs text-[#9A9A9A] mono">No research signal row for {activeTicker}.</p>
            {/if}
          </div>

          <!-- Fundamentals & Watchlist -->
          <div class="p-3 border-b border-[#282828]">
            <h2 class="text-[11px] uppercase tracking-wider text-[#9A9A9A] font-semibold mb-2">Fundamentals</h2>
            {#if inspectData?.fundamentals}
              <div class="grid grid-cols-2 gap-y-1 text-xs mono">
                <span class="text-[#9A9A9A]">Sector</span>
                <span class="text-right text-white">{inspectData.fundamentals.sector ?? 'Unclassified'}</span>
                <span class="text-[#9A9A9A]">P/E</span>
                <span class="text-right text-[#B3B3B3]">{inspectData.fundamentals.pe?.toFixed(1) ?? '-'}x</span>
                <span class="text-[#9A9A9A]">P/B</span>
                <span class="text-right text-[#B3B3B3]">{inspectData.fundamentals.pb?.toFixed(1) ?? '-'}x</span>
                <span class="text-[#9A9A9A]">ROE</span>
                <span class="text-right text-[#1DB954]">
                  {inspectData.fundamentals.roe != null ? `${(inspectData.fundamentals.roe * 100).toFixed(1)}%` : '-'}
                </span>
                <span class="text-[#9A9A9A]">D/E</span>
                <span class="text-right text-[#B3B3B3]">{inspectData.fundamentals.der?.toFixed(2) ?? '-'}</span>
              </div>
            {:else}
              <p class="text-xs text-[#9A9A9A] mono">No local fundamentals row.</p>
            {/if}
          </div>

          <div class="p-3 flex-1 min-h-[160px] flex flex-col">
            <h2 class="text-[11px] uppercase tracking-wider text-[#9A9A9A] font-semibold mb-2">Watchlist</h2>
            <div class="space-y-1 max-h-48 overflow-y-auto mono text-xs">
              {#each tickers.slice(0, 30) as tk}
                <button
                  class="w-full text-left px-2 py-1 rounded-[2px] cursor-pointer flex justify-between {tk === activeTicker
                    ? 'bg-[#242424] border-l-2 border-[#1DB954] text-white'
                    : 'text-[#B3B3B3] hover:bg-[#242424]'}"
                  onclick={() => loadInspect(tk)}
                >
                  <span>{tk}</span>
                </button>
              {/each}
            </div>
            <p class="text-[11px] text-[#9A9A9A] border-t border-[#282828] pt-2 mt-auto">
              Simulasi sudut pandang. Bukan nasihat investasi.
            </p>
          </div>
        </aside>
      </div>

    {:else if activeView === 'scanner'}
      <div class="flex flex-col h-full overflow-hidden">
        <!-- 6-Factor Macro Regime Strip -->
        <div class="shrink-0 bg-[#181818] border-b border-[#282828] px-3 py-2">
          <div class="flex flex-wrap items-center justify-between gap-2 mb-1.5">
            <div class="flex items-center gap-2 mono text-xs">
              <span class="text-[11px] uppercase tracking-wider text-[#9A9A9A] font-semibold">Macro Regime (6-Factor PIT)</span>
              {#if currentMacro}
                <span class="px-1.5 py-0.5 text-[10px] font-bold rounded-[2px] bg-[#E8B84B] text-[#121212]">
                  {currentMacro.regime_tag ?? 'NEUTRAL'}
                </span>
                <span class="text-[10px] text-[#9A9A9A]">avail {currentMacro.avail_date}</span>
              {/if}
            </div>
            <span class="px-1.5 py-0.5 text-[10px] mono rounded-[2px] bg-[#E8B84B] text-[#121212] font-semibold">
              RESEARCH AS-OF {snapMeta.data_as_of ?? 'N/A'}
            </span>
          </div>

          <div class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 mono text-xs">
            <div class="bg-[#121212] border border-[#282828] px-2.5 py-1.5 rounded-[2px]">
              <div class="text-[10px] text-[#9A9A9A]">1. USD/IDR</div>
              <div class="text-white font-semibold">
                {currentMacro?.usdidr_mid?.toFixed(0) ?? '-'}
                <span class="text-[10px] ml-1 {deltaColor(-(currentMacro?.usdidr_ret_20d ?? 0) * 100)}">
                  {formatDeltaPct(currentMacro?.usdidr_ret_20d != null ? currentMacro.usdidr_ret_20d * 100 : null, 1)}
                </span>
              </div>
            </div>
            <div class="bg-[#121212] border border-[#282828] px-2.5 py-1.5 rounded-[2px]">
              <div class="text-[10px] text-[#9A9A9A]">2. EIDO Ret / Flow</div>
              <div class="font-semibold {deltaColor((currentMacro?.eido_ret_20d ?? 0) * 100)}">
                {formatDeltaPct(currentMacro?.eido_ret_20d != null ? currentMacro.eido_ret_20d * 100 : null, 1)}
                <span class="text-[10px] text-[#B3B3B3] ml-1">
                  ({formatDeltaPct(currentMacro?.eido_flow_pct_20d != null ? currentMacro.eido_flow_pct_20d * 100 : null, 1)})
                </span>
              </div>
            </div>
            <div class="bg-[#121212] border border-[#282828] px-2.5 py-1.5 rounded-[2px]">
              <div class="text-[10px] text-[#9A9A9A]">3. IDX ETF Flow</div>
              <div class="font-semibold {deltaColor((currentMacro?.idx_etf_flow_pct_20d ?? 0) * 100)}">
                {formatDeltaPct(currentMacro?.idx_etf_flow_pct_20d != null ? currentMacro.idx_etf_flow_pct_20d * 100 : null, 2)}
              </div>
            </div>
            <div class="bg-[#121212] border border-[#282828] px-2.5 py-1.5 rounded-[2px]">
              <div class="text-[10px] text-[#9A9A9A]">4. Brent 20D</div>
              <div class="font-semibold {deltaColor((currentMacro?.brent_ret_20d ?? 0) * 100)}">
                {formatDeltaPct(currentMacro?.brent_ret_20d != null ? currentMacro.brent_ret_20d * 100 : null, 1)}
              </div>
            </div>
            <div class="bg-[#121212] border border-[#282828] px-2.5 py-1.5 rounded-[2px]">
              <div class="text-[10px] text-[#9A9A9A]">5. Gold 20D</div>
              <div class="font-semibold {deltaColor((currentMacro?.gld_ret_20d ?? 0) * 100)}">
                {formatDeltaPct(currentMacro?.gld_ret_20d != null ? currentMacro.gld_ret_20d * 100 : null, 1)}
              </div>
            </div>
            <div class="bg-[#121212] border border-[#282828] px-2.5 py-1.5 rounded-[2px]">
              <div class="text-[10px] text-[#9A9A9A]">6. PIHPS Food MoM</div>
              <div class="font-semibold {deltaColor(-(currentMacro?.pihps_trad_mom_21d ?? 0) * 100)}">
                {formatDeltaPct(currentMacro?.pihps_trad_mom_21d != null ? currentMacro.pihps_trad_mom_21d * 100 : null, 2)}
              </div>
            </div>
          </div>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-12 flex-1 min-h-0 overflow-y-auto lg:overflow-hidden">
          <!-- Scanner Table (8 cols) -->
          <section class="lg:col-span-8 flex flex-col border-b lg:border-b-0 lg:border-r border-[#282828] min-h-[360px] lg:min-h-0">
            <div class="px-3 py-2 bg-[#181818] border-b border-[#282828] flex flex-wrap items-center justify-between gap-2">
              <div class="flex items-center gap-2">
                <div class="flex items-center bg-[#121212] border border-[#282828] rounded-[2px] p-0.5 mono text-[11px]">
                  <button
                    class="px-2.5 py-0.5 rounded-[2px] cursor-pointer {scannerMode === 'pit'
                      ? 'bg-[#1DB954] text-black font-semibold'
                      : 'text-[#B3B3B3] hover:text-white'}"
                    onclick={() => (scannerMode = 'pit')}
                  >
                    PIT + Research
                  </button>
                  <button
                    class="px-2.5 py-0.5 rounded-[2px] cursor-pointer {scannerMode === 'onnx'
                      ? 'bg-[#1DB954] text-black font-semibold'
                      : 'text-[#B3B3B3] hover:text-white'}"
                    onclick={() => {
                      scannerMode = 'onnx';
                      if (onnxSignals.length === 0 && !scannerLoading) {
                        loadScannerOnnx();
                      }
                    }}
                  >
                    Live ONNX
                  </button>
                </div>

                {#if scannerMode === 'pit'}
                  <button
                    class="px-2 py-0.5 text-[11px] mono rounded-[2px] border border-[#535353] cursor-pointer text-[#B3B3B3] hover:text-white"
                    onclick={() => {
                      inIdx500 = !inIdx500;
                      loadScreenerData();
                    }}
                  >
                    {inIdx500 ? 'IDX500 ONLY' : 'ALL IDX'}
                  </button>
                {:else}
                  <button
                    class="px-2 py-0.5 text-[11px] mono rounded-[2px] border border-[#535353] cursor-pointer text-[#B3B3B3] hover:text-white disabled:opacity-50"
                    disabled={scannerLoading}
                    onclick={loadScannerOnnx}
                  >
                    {scannerLoading ? 'Loading...' : 'Refresh'}
                  </button>
                {/if}
              </div>

              <input
                bind:value={scannerFilter}
                placeholder="Filter ticker / sector…"
                class="bg-[#121212] border border-[#282828] rounded-[2px] px-2 py-1 text-xs mono text-white placeholder-[#9A9A9A] w-44"
              />
            </div>

            {#if scannerMode === 'onnx' && scannerError}
              <div class="mx-3 mt-2 p-2 bg-[#121212] border border-[#E22134] rounded-[2px] text-xs mono text-[#E22134] flex items-center justify-between gap-2">
                <span>ONNX scan error: {scannerError}</span>
                <button
                  class="px-2 py-0.5 text-[10px] rounded-[2px] border border-[#E22134] text-[#E22134] hover:bg-[#242424] cursor-pointer shrink-0"
                  onclick={loadScannerOnnx}
                >
                  Retry
                </button>
              </div>
            {/if}

            <div class="flex-1 overflow-y-auto">
              {#if scannerMode === 'pit'}
                <table class="w-full text-xs mono border-collapse">
                  <thead class="sticky top-0 bg-[#181818] border-b border-[#282828] text-[#9A9A9A]">
                    <tr>
                      <th class="text-left px-3 py-2">
                        <button class="cursor-pointer hover:text-white" onclick={() => togglePitSort('symbol')}>Ticker</button>
                      </th>
                      <th class="text-right px-2 py-2">
                        <button class="cursor-pointer hover:text-white" onclick={() => togglePitSort('close_idr')}>Close</button>
                      </th>
                      <th class="text-right px-2 py-2">
                        <button class="cursor-pointer hover:text-white" onclick={() => togglePitSort('factor_rank_pct')}>Rank</button>
                      </th>
                      <th class="text-right px-2 py-2">
                        <button class="cursor-pointer hover:text-white" onclick={() => togglePitSort('roe_ann')}>ROE</button>
                      </th>
                      <th class="text-right px-2 py-2">
                        <button class="cursor-pointer hover:text-white" onclick={() => togglePitSort('rev_yoy')}>RevYoY</button>
                      </th>
                      <th class="text-right px-2 py-2">
                        <button class="cursor-pointer hover:text-white" onclick={() => togglePitSort('smart_vs_retail_d3m')}>KSEI 3M</button>
                      </th>
                      <th class="text-right px-2 py-2">
                        <button class="cursor-pointer hover:text-white" onclick={() => togglePitSort('earnings_yield_pit')}>EYld</button>
                      </th>
                      <th class="text-right px-2 py-2">
                        <button class="cursor-pointer hover:text-white" onclick={() => togglePitSort('alpha_z')}>Alpha Z</button>
                      </th>
                      <th class="text-left px-3 py-2">Flags</th>
                    </tr>
                  </thead>
                  <tbody>
                    {#each filteredPitRows as r, idx}
                      <tr
                        class="border-b border-[#282828] {orderTicker.trim().toUpperCase() === r.symbol.toUpperCase()
                          ? 'bg-[#242424] border-l-2 border-l-[#1DB954]'
                          : idx % 2 === 0
                            ? 'bg-[#181818]'
                            : 'bg-[#121212]'} hover:bg-[#242424]"
                      >
                        <td class="px-3 py-1.5">
                          <div class="flex items-center gap-2">
                            <button
                              class="font-semibold text-white hover:text-[#1DB954] cursor-pointer text-left"
                              onclick={() => selectPitRow(r)}
                            >
                              {r.symbol}
                            </button>
                            <button
                              class="text-[10px] text-[#9A9A9A] hover:text-white cursor-pointer"
                              onclick={() => {
                                switchView('inspect');
                                loadInspect(r.symbol);
                              }}
                              title="Inspect chart"
                            >
                              [CHART]
                            </button>
                          </div>
                        </td>
                        <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{r.close_idr?.toFixed(0)}</td>
                        <td class="px-2 py-1.5 text-right text-[#1DB954]">{r.factor_rank_pct?.toFixed(1) ?? '-'}</td>
                        <td class="px-2 py-1.5 text-right text-[#B3B3B3]">
                          {r.roe_ann != null ? `${(r.roe_ann * 100).toFixed(1)}%` : '-'}
                        </td>
                        <td class="px-2 py-1.5 text-right text-[#B3B3B3]">
                          {r.rev_yoy != null ? `${(r.rev_yoy * 100).toFixed(1)}%` : '-'}
                        </td>
                        <td class="px-2 py-1.5 text-right {deltaColor(toPct(r.smart_vs_retail_d3m))}">
                          {r.smart_vs_retail_d3m != null ? formatDeltaPct(toPct(r.smart_vs_retail_d3m), 2) : '-'}
                        </td>
                        <td class="px-2 py-1.5 text-right text-[#B3B3B3]">
                          {r.earnings_yield_pit != null ? `${(r.earnings_yield_pit * 100).toFixed(1)}%` : '-'}
                        </td>
                        <td class="px-2 py-1.5 text-right {deltaColor(r.alpha_z ?? 0)}">
                          {r.alpha_z != null ? r.alpha_z.toFixed(2) : '-'}
                        </td>
                        <td class="px-3 py-1.5 whitespace-nowrap">
                          {#if r.ey_quarantined}<span class="px-1 mr-1 rounded-[2px] bg-[#E22134] text-white text-[10px] font-semibold">EY!</span>{/if}
                          {#if r.revenue_quarantined}<span class="px-1 mr-1 rounded-[2px] bg-[#E22134] text-white text-[10px] font-semibold">REV!</span>{/if}
                          {#if r.currency_switched}<span class="px-1 mr-1 rounded-[2px] bg-[#E8B84B] text-[#121212] text-[10px] font-semibold">FX</span>{/if}
                          {#if r.avail_source === 'statutory_lag'}<span class="px-1 mr-1 rounded-[2px] bg-[#282828] text-[#B3B3B3] text-[10px]">ST</span>{/if}
                          {#if r.research_model_id}<span class="px-1 rounded-[2px] bg-[#E8B84B] text-[#121212] text-[10px] font-semibold">RES</span>{/if}
                          {#if !r.ey_quarantined && !r.revenue_quarantined && !r.currency_switched && r.avail_source !== 'statutory_lag' && !r.research_model_id}
                            <span class="text-[#9A9A9A]">-</span>
                          {/if}
                        </td>
                      </tr>
                    {/each}
                  </tbody>
                </table>
              {:else}
                <table class="w-full text-xs mono border-collapse">
                  <thead class="sticky top-0 bg-[#181818] border-b border-[#282828] text-[#9A9A9A]">
                    <tr>
                      <th class="text-left px-3 py-2">
                        <button class="cursor-pointer hover:text-white" onclick={() => toggleOnnxSort('ticker')}>Ticker</button>
                      </th>
                      <th class="text-left px-2 py-2">
                        <button class="cursor-pointer hover:text-white" onclick={() => toggleOnnxSort('signal')}>Signal</button>
                      </th>
                      <th class="text-right px-2 py-2">
                        <button class="cursor-pointer hover:text-white" onclick={() => toggleOnnxSort('price_idr')}>Price</button>
                      </th>
                      <th class="text-right px-2 py-2">
                        <button class="cursor-pointer hover:text-white" onclick={() => toggleOnnxSort('score_pct')}>Score</button>
                      </th>
                      <th class="text-right px-2 py-2">
                        <button class="cursor-pointer hover:text-white" onclick={() => toggleOnnxSort('p_profit')}>P(Profit)</button>
                      </th>
                      <th class="text-right px-2 py-2">MC%</th>
                      <th class="text-right px-2 py-2">Unc</th>
                      <th class="text-right px-2 py-2">SL</th>
                      <th class="text-right px-2 py-2">TP</th>
                      <th class="text-left px-3 py-2">
                        <button class="cursor-pointer hover:text-white" onclick={() => toggleOnnxSort('track')}>Track</button>
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {#each filteredOnnxSignals as s, idx}
                      <tr
                        class="border-b border-[#282828] {orderTicker.trim().toUpperCase() === s.ticker.toUpperCase()
                          ? 'bg-[#242424] border-l-2 border-l-[#1DB954]'
                          : idx % 2 === 0
                            ? 'bg-[#181818]'
                            : 'bg-[#121212]'} hover:bg-[#242424]"
                      >
                        <td class="px-3 py-1.5">
                          <button
                            class="font-semibold text-white hover:text-[#1DB954] cursor-pointer"
                            onclick={() => selectOnnxSignal(s)}
                          >
                            {s.ticker}
                          </button>
                        </td>
                        <td class="px-2 py-1.5 font-semibold {s.signal === 'BUY' ? 'text-[#1DB954]' : s.signal === 'SELL' ? 'text-[#E22134]' : 'text-[#B3B3B3]'}">
                          {s.signal}
                        </td>
                        <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{s.price_idr.toFixed(0)}</td>
                        <td class="px-2 py-1.5 text-right text-white">{s.score_pct.toFixed(1)}%</td>
                        <td class="px-2 py-1.5 text-right text-[#1DB954]">
                          {s.p_profit != null ? `${(s.p_profit * 100).toFixed(1)}%` : '-'}
                        </td>
                        <td class="px-2 py-1.5 text-right text-white">{formatMetaConfidence(s.meta_confidence)}</td>
                        <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{formatUncertainty(s.uncertainty)}</td>
                        <td class="px-2 py-1.5 text-right text-[#E22134]">{s.stop_loss_idr.toFixed(0)}</td>
                        <td class="px-2 py-1.5 text-right text-[#1DB954]">{s.take_profit_idr.toFixed(0)}</td>
                        <td class="px-3 py-1.5 whitespace-nowrap">
                          <div class="inline-flex items-center gap-1">
                            <span
                              class="px-1.5 py-0.5 text-[10px] rounded-[2px] font-semibold {s.track === 'production'
                                ? 'bg-[#1DB954] text-black'
                                : s.track.includes('research')
                                  ? 'bg-[#E8B84B] text-[#121212]'
                                  : 'bg-[#282828] text-[#B3B3B3]'}"
                            >
                              {s.track.toUpperCase()}
                            </span>
                            {#if formatContractBadge(s.model_contract)}
                              <span class="px-1 py-0.5 text-[10px] rounded-[2px] font-semibold {contractBadgeTone(s.model_contract)}">
                                {formatContractBadge(s.model_contract)}
                              </span>
                            {/if}
                          </div>
                        </td>
                      </tr>
                    {:else}
                      <tr>
                        <td colspan="10" class="px-3 py-4 text-[#9A9A9A]">
                          {scannerLoading
                            ? 'Loading Live ONNX signals...'
                            : scannerError
                              ? 'Failed to load Live ONNX signals. Retry above.'
                              : 'No live signals (authenticate via `folium ui` or check OHLCV bars).'}
                        </td>
                      </tr>
                    {/each}
                  </tbody>
                </table>
              {/if}
            </div>
          </section>

          <!-- Fail-Closed Order Ticket Sidebar (4 cols) -->
          <aside class="lg:col-span-4 p-4 bg-[#181818] overflow-y-auto flex flex-col gap-3">
            <div class="flex items-center justify-between border-b border-[#282828] pb-2">
              <h3 class="text-xs font-semibold uppercase tracking-wider text-white">IDX Order Ticket (Paper)</h3>
              <span class="text-[10px] mono px-1.5 py-0.5 rounded-[2px] bg-[#242424] text-[#B3B3B3]">FAIL-CLOSED</span>
            </div>

            {#if orderSubmissionLocked}
              <div class="p-2.5 bg-[#121212] border border-[#E22134] rounded-[2px] text-xs mono space-y-1">
                <div class="text-[#E22134] font-bold">SUBMISSION LOCKED</div>
                {#each orderLockReasons as reason}
                  <div class="text-[#B3B3B3]">- {reason}</div>
                {/each}
              </div>
            {/if}

            <div class="grid grid-cols-2 gap-2">
              <button
                class="py-1.5 text-xs font-semibold rounded-[2px] cursor-pointer {orderSide === 'BUY'
                  ? 'bg-[#1DB954] text-black'
                  : 'bg-[#242424] text-[#B3B3B3]'}"
                onclick={() => {
                  orderSide = 'BUY';
                  orderPreview = null;
                }}
              >
                BUY
              </button>
              <button
                class="py-1.5 text-xs font-semibold rounded-[2px] cursor-pointer {orderSide === 'SELL'
                  ? 'bg-[#E22134] text-white'
                  : 'bg-[#242424] text-[#B3B3B3]'}"
                onclick={() => {
                  orderSide = 'SELL';
                  orderPreview = null;
                }}
              >
                SELL
              </button>
            </div>

            <label class="text-xs text-[#B3B3B3] block">
              Ticker
              <input
                bind:value={orderTicker}
                oninput={() => {
                  orderPreview = null;
                  orderLockedResearch = false;
                  orderModelId = null;
                }}
                class="mt-1 w-full bg-[#121212] border border-[#282828] rounded-[2px] px-2 py-1.5 mono text-white"
              />
            </label>

            <label class="text-xs text-[#B3B3B3] block">
              Lots (1 lot = 100 shares)
              <input
                type="number"
                min="1"
                bind:value={orderLots}
                oninput={() => (orderPreview = null)}
                class="mt-1 w-full bg-[#121212] border border-[#282828] rounded-[2px] px-2 py-1.5 mono text-white"
              />
            </label>

            <label class="text-xs text-[#B3B3B3] block">
              Price (IDR)
              <input
                type="number"
                min="1"
                bind:value={orderPrice}
                oninput={() => (orderPreview = null)}
                class="mt-1 w-full bg-[#121212] border border-[#282828] rounded-[2px] px-2 py-1.5 mono text-white"
              />
            </label>

            {#if orderModelId}
              <div class="flex items-center justify-between text-[11px] mono px-2 py-1 bg-[#121212] border border-[#282828] rounded-[2px]">
                <span class="text-[#9A9A9A]">Model Attribution</span>
                <span class={orderLockedResearch ? 'text-[#E8B84B]' : 'text-[#1DB954]'}>{orderModelId}</span>
              </div>
            {/if}

            <button
              disabled={orderSubmissionLocked || orderBusy}
              class="w-full py-2 text-xs font-semibold rounded-[2px] border border-[#535353] text-white hover:bg-[#242424] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
              onclick={handlePreviewOrder}
            >
              {orderBusy ? 'Checking Risk…' : 'Preview Pre-Trade Risk'}
            </button>

            {#if orderPreview}
              <div class="p-3 bg-[#121212] border border-[#282828] rounded-[2px] text-xs mono space-y-1">
                <div class="flex justify-between">
                  <span class="text-[#9A9A9A]">Verdict</span>
                  <span class={orderPreview.verdict === 'APPROVED' ? 'text-[#1DB954] font-bold' : 'text-[#E22134] font-bold'}>
                    {orderPreview.verdict}
                  </span>
                </div>
                <div class="flex justify-between"><span>Exec Price</span><span>{formatIdr(orderPreview.execution_price_idr)}</span></div>
                <div class="flex justify-between"><span>Commission</span><span>{formatIdr(orderPreview.commission_idr)}</span></div>
                <div class="flex justify-between"><span>Tax + Levy</span><span>{formatIdr(orderPreview.tax_idr + orderPreview.levy_idr)}</span></div>
                <div class="flex justify-between"><span>Slippage Audit</span><span>{formatIdr(orderPreview.slippage_audit_idr)}</span></div>
                <div class="flex justify-between"><span>Cash Impact</span><span>{formatIdr(orderPreview.cash_impact_idr)}</span></div>
                <div class="flex justify-between"><span>Pos Weight</span><span>{orderPreview.post_trade_position_pct.toFixed(1)}%</span></div>
                <div class="flex justify-between"><span>Sector Weight</span><span>{orderPreview.post_trade_sector_pct.toFixed(1)}%</span></div>
                <div class="flex justify-between">
                  <span>95% VaR</span>
                  <span>
                    {orderPreview.portfolio_var_95_pct != null
                      ? `${orderPreview.portfolio_var_95_pct.toFixed(2)}%`
                      : '-'}
                  </span>
                </div>
              </div>
            {/if}

            {#if orderMsg}
              <p class="text-xs mono {orderLockedResearch ? 'text-[#E8B84B]' : 'text-[#B3B3B3]'}">{orderMsg}</p>
            {/if}

            <button
              disabled={orderSubmissionLocked || orderBusy || orderPreview?.verdict !== 'APPROVED'}
              class="w-full py-2 text-xs font-bold rounded-[2px] bg-[#1DB954] text-black disabled:opacity-40 disabled:cursor-not-allowed hover:bg-[#1ED760] cursor-pointer"
              onclick={handleSubmitOrder}
            >
              {orderLockedResearch
                ? 'Research track: replay only'
                : riskStatus?.kill_switch_active
                  ? 'Kill-Switch Active'
                  : wsStatus !== 'connected'
                    ? 'WS Disconnected - Locked'
                    : 'Submit Order'}
            </button>

            <p class="text-[11px] text-[#9A9A9A] mt-auto border-t border-[#282828] pt-2">
              Simulasi sudut pandang. Bukan nasihat investasi.
            </p>
          </aside>
        </div>
      </div>

    {:else if activeView === 'backtest'}
      <div class="flex flex-col h-full p-4 gap-3 overflow-y-auto">
        <!-- Walk-Forward Arena Comparison Table -->
        <div class="bg-[#181818] border border-[#282828] rounded-[2px]">
          <div class="px-3 py-2 border-b border-[#282828] flex flex-wrap items-center justify-between gap-2">
            <h2 class="text-xs font-semibold uppercase tracking-wider text-white">Walk-Forward Arena</h2>
            <div class="flex items-center gap-2">
              <span class="text-[11px] mono text-[#9A9A9A]">Single-slippage IDX costs · Real OOS / OHLCV replay</span>
              <button
                class="px-2 py-0.5 text-[11px] mono rounded-[2px] border border-[#535353] cursor-pointer text-[#B3B3B3] hover:text-white disabled:opacity-50"
                disabled={arenaLoading}
                onclick={() => loadArena(true)}
              >
                {arenaLoading ? 'Loading...' : 'Refresh'}
              </button>
            </div>
          </div>
          <div class="overflow-x-auto">
            <table class="w-full text-xs mono border-collapse">
              <thead class="text-[#9A9A9A] border-b border-[#282828]">
                <tr>
                  <th class="text-left px-3 py-2">Strategy</th>
                  <th class="text-left px-2 py-2">Track</th>
                  <th class="text-right px-2 py-2">Total Ret</th>
                  <th class="text-right px-2 py-2">CAGR</th>
                  <th class="text-right px-2 py-2">Sharpe</th>
                  <th class="text-right px-2 py-2">Sortino</th>
                  <th class="text-right px-2 py-2">DSR</th>
                  <th class="text-right px-2 py-2">Max DD</th>
                  <th class="text-right px-2 py-2">Win Rate</th>
                  <th class="text-right px-2 py-2">Trades</th>
                  <th class="text-left px-2 py-2">Notes</th>
                  <th class="text-right px-3 py-2">Action</th>
                </tr>
              </thead>
              <tbody>
                {#if arenaError}
                  <tr class="border-b border-[#282828] bg-[#121212]">
                    <td colspan="12" class="px-3 py-2 text-[#E22134]">
                      <div class="flex items-center justify-between gap-2">
                        <span>Arena error: {arenaError}</span>
                        <button
                          class="px-2 py-0.5 text-[10px] rounded-[2px] border border-[#E22134] text-[#E22134] hover:bg-[#242424] cursor-pointer shrink-0 disabled:opacity-50"
                          disabled={arenaLoading}
                          onclick={() => loadArena(true)}
                        >
                          Retry
                        </button>
                      </div>
                    </td>
                  </tr>
                {/if}
                {#each arenaEntries as a}
                  <tr class="border-b border-[#282828] {btStrategyChoice === a.strategy_id ? 'bg-[#242424]' : ''}">
                    <td class="px-3 py-1.5 font-semibold text-white">{a.label}</td>
                    <td class="px-2 py-1.5">
                      <span
                        class="px-1.5 py-0.5 text-[10px] rounded-[2px] font-semibold {a.track === 'production'
                          ? 'bg-[#1DB954] text-black'
                          : a.track === 'research'
                            ? 'bg-[#E8B84B] text-[#121212]'
                            : 'bg-[#282828] text-[#B3B3B3]'}"
                      >
                        {a.track.toUpperCase()}
                      </span>
                    </td>
                    <td class="px-2 py-1.5 text-right {a.available ? deltaColor(a.total_return_pct) : 'text-[#9A9A9A]'}">
                      {a.available ? `${a.total_return_pct.toFixed(2)}%` : '-'}
                    </td>
                    <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{a.available ? `${a.cagr_pct.toFixed(2)}%` : '-'}</td>
                    <td class="px-2 py-1.5 text-right text-white">{a.available ? a.sharpe.toFixed(2) : '-'}</td>
                    <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{a.available ? a.sortino.toFixed(2) : '-'}</td>
                    <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{a.available && a.deflated_sharpe != null ? `${(a.deflated_sharpe * 100).toFixed(0)}%` : '-'}</td>
                    <td class="px-2 py-1.5 text-right text-[#E22134]">{a.available ? `${a.max_drawdown_pct.toFixed(2)}%` : '-'}</td>
                    <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{a.available ? `${a.win_rate.toFixed(1)}%` : '-'}</td>
                    <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{a.available ? a.n_trades : '-'}</td>
                    <td class="px-2 py-1.5 text-[#9A9A9A] max-w-[220px] truncate" title={a.notes}>{a.notes}</td>
                    <td class="px-3 py-1.5 text-right">
                      <button
                        disabled={!a.available}
                        class="px-2 py-0.5 text-[11px] rounded-[2px] border border-[#535353] text-white hover:bg-[#282828] cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed"
                        onclick={() => {
                          btStrategyChoice = a.strategy_id;
                          handleRunBacktest();
                        }}
                      >
                        Run
                      </button>
                    </td>
                  </tr>
                {:else}
                  {#if arenaLoading}
                    <tr>
                      <td colspan="12" class="px-3 py-3 text-[#9A9A9A]">Computing Walk-Forward Arena...</td>
                    </tr>
                  {:else if !arenaError}
                    <tr>
                      <td colspan="12" class="px-3 py-3 text-[#9A9A9A]">Arena entries unavailable (check session authentication).</td>
                    </tr>
                  {/if}
                {/each}
              </tbody>
            </table>
          </div>
        </div>

        <!-- Strategy Runner & HTML Report Download -->
        <div class="flex flex-wrap items-center justify-between gap-3 bg-[#181818] border border-[#282828] p-3 rounded-[2px]">
          <div class="flex flex-wrap items-center gap-3 mono text-xs">
            <label class="flex items-center gap-2 text-[#B3B3B3]">
              Strategy
              <select
                bind:value={btStrategyChoice}
                class="bg-[#121212] border border-[#535353] rounded-[2px] px-2 py-1 text-white"
              >
                {#each btOptions as opt}
                  <option value={opt.id}>{opt.label}</option>
                {/each}
              </select>
            </label>

            {#if selectedBtOption.mode === 'oos_replay'}
              <label class="flex items-center gap-2 text-[#B3B3B3]">
                Threshold
                <input
                  type="number"
                  step="0.05"
                  min="0.1"
                  max="0.95"
                  bind:value={btThreshold}
                  class="w-20 bg-[#121212] border border-[#535353] rounded-[2px] px-2 py-1 text-white"
                />
              </label>
            {/if}
          </div>

          <div class="flex items-center gap-2">
            <button
              disabled={btDownloading}
              class="px-3 py-1.5 text-xs mono rounded-[2px] border border-[#535353] text-white hover:bg-[#242424] cursor-pointer disabled:opacity-50"
              onclick={handleDownloadHtmlReport}
            >
              {btDownloading ? 'Exporting…' : 'Download HTML Report'}
            </button>
            <button
              disabled={btRunning}
              class="px-4 py-1.5 text-xs font-bold rounded-[2px] bg-[#1DB954] text-black hover:bg-[#1ED760] cursor-pointer disabled:opacity-50"
              onclick={handleRunBacktest}
            >
              {btRunning ? 'Running…' : 'Run Backtest'}
            </button>
          </div>
        </div>

        {#if btError}
          <div class="p-2.5 bg-[#181818] border border-[#E22134] rounded-[2px] text-xs mono text-[#E22134]">
            {btError}
          </div>
        {/if}

        {#if backtest}
          <div class="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2 mono">
            {#each [
              ['Strategy', backtest.strategy],
              ['Total Ret', `${backtest.metrics.total_return_pct.toFixed(2)}%`],
              ['CAGR', `${backtest.metrics.cagr_pct.toFixed(2)}%`],
              ['Sharpe', backtest.metrics.sharpe_ratio.toFixed(2)],
              ['Sortino', backtest.metrics.sortino_ratio.toFixed(2)],
              ['Max DD', `${backtest.metrics.max_drawdown_pct.toFixed(2)}%`],
              ['Ulcer', backtest.metrics.ulcer_index != null ? `${backtest.metrics.ulcer_index.toFixed(2)}%` : '-'],
              ['Pain', backtest.metrics.pain_ratio != null ? backtest.metrics.pain_ratio.toFixed(2) : '-'],
              ['DSR', backtest.metrics.deflated_sharpe != null ? `${(backtest.metrics.deflated_sharpe * 100).toFixed(0)}%` : '-'],
              ['Win Rate', `${backtest.metrics.win_rate_pct.toFixed(1)}%`],
              ['Trades', `${backtest.metrics.n_trades}`],
              ['Gated', `${(backtest.metrics.blocked_illiquid ?? 0) + (backtest.metrics.blocked_ara_arb ?? 0)}`],
            ] as [k, v]}
              <div class="bg-[#181818] border border-[#282828] p-2.5 rounded-[2px]">
                <div class="text-[10px] text-[#9A9A9A]">{k}</div>
                <div class="text-sm font-semibold text-white truncate" title={v}>{v}</div>
              </div>
            {/each}
          </div>

          <div class="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <div class="bg-[#181818] border border-[#282828] p-2 rounded-[2px]">
              <div class="flex justify-between items-center px-1 pb-1 text-[11px] mono">
                <span class="text-[#B3B3B3]">Equity vs Benchmark (IDR)</span>
                <span class="text-[#9A9A9A]">Green: Strategy · Dashed: Benchmark</span>
              </div>
              <div bind:this={eqContainer}></div>
            </div>
            <div class="bg-[#181818] border border-[#282828] p-2 rounded-[2px]">
              <div class="px-1 pb-1 text-[11px] mono text-[#B3B3B3]">Underwater Drawdown (%)</div>
              <div bind:this={ddContainer}></div>
            </div>
          </div>

          <!-- Per-Fold Metrics Table -->
          <div class="bg-[#181818] border border-[#282828] rounded-[2px]">
            <div class="px-3 py-2 border-b border-[#282828] text-xs font-semibold uppercase tracking-wider text-white">
              Per-Fold Walk-Forward Metrics ({backtest.folds.length})
            </div>
            <div class="overflow-x-auto">
              <table class="w-full text-xs mono border-collapse">
                <thead class="text-[#9A9A9A] border-b border-[#282828]">
                  <tr>
                    <th class="text-left px-3 py-1.5">Fold</th>
                    <th class="text-left px-2 py-1.5">Start</th>
                    <th class="text-left px-2 py-1.5">End</th>
                    <th class="text-right px-2 py-1.5">Bars</th>
                    <th class="text-right px-2 py-1.5">Return</th>
                    <th class="text-right px-2 py-1.5">Max DD</th>
                    <th class="text-right px-2 py-1.5">Sharpe</th>
                    <th class="text-right px-2 py-1.5">Trades</th>
                    <th class="text-right px-3 py-1.5">Win Rate</th>
                  </tr>
                </thead>
                <tbody>
                  {#each backtest.folds as f}
                    <tr class="border-b border-[#282828]">
                      <td class="px-3 py-1.5 text-white">Fold {f.fold_id}</td>
                      <td class="px-2 py-1.5 text-[#B3B3B3]">{f.start_date}</td>
                      <td class="px-2 py-1.5 text-[#B3B3B3]">{f.end_date}</td>
                      <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{f.n_bars}</td>
                      <td class="px-2 py-1.5 text-right {deltaColor(f.total_return_pct)}">{f.total_return_pct.toFixed(2)}%</td>
                      <td class="px-2 py-1.5 text-right text-[#E22134]">{f.max_drawdown_pct.toFixed(2)}%</td>
                      <td class="px-2 py-1.5 text-right text-white">{f.sharpe.toFixed(2)}</td>
                      <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{f.n_trades}</td>
                      <td class="px-3 py-1.5 text-right text-[#B3B3B3]">{f.win_rate.toFixed(1)}%</td>
                    </tr>
                  {/each}
                </tbody>
              </table>
            </div>
          </div>

          <!-- Executed Trades Table -->
          <div class="bg-[#181818] border border-[#282828] rounded-[2px]">
            <div class="px-3 py-2 border-b border-[#282828] text-xs font-semibold uppercase tracking-wider text-white">
              Simulated Trades ({backtest.trades.length})
            </div>
            <div class="max-h-64 overflow-y-auto">
              <table class="w-full text-xs mono border-collapse">
                <thead class="sticky top-0 bg-[#181818] text-[#9A9A9A] border-b border-[#282828]">
                  <tr>
                    <th class="text-left px-3 py-1.5">Date</th>
                    <th class="text-left px-2 py-1.5">Ticker</th>
                    <th class="text-left px-2 py-1.5">Side</th>
                    <th class="text-right px-2 py-1.5">Shares</th>
                    <th class="text-right px-2 py-1.5">Price</th>
                    <th class="text-right px-3 py-1.5">Realized P&L</th>
                  </tr>
                </thead>
                <tbody>
                  {#each backtest.trades.slice(0, 200) as tr}
                    <tr class="border-b border-[#282828]">
                      <td class="px-3 py-1 text-[#9A9A9A]">{tr.date}</td>
                      <td class="px-2 py-1 text-white font-semibold">{tr.ticker}</td>
                      <td class="px-2 py-1 {tr.side === 'BUY' ? 'text-[#1DB954]' : 'text-[#E22134]'}">{tr.side}</td>
                      <td class="px-2 py-1 text-right text-[#B3B3B3]">{tr.shares}</td>
                      <td class="px-2 py-1 text-right text-[#B3B3B3]">{formatIdr(tr.price_idr)}</td>
                      <td class="px-3 py-1 text-right {tr.pnl_idr != null ? deltaColor(tr.pnl_idr) : 'text-[#9A9A9A]'}">
                        {tr.pnl_idr != null ? formatIdr(tr.pnl_idr) : '-'}
                      </td>
                    </tr>
                  {:else}
                    <tr><td colspan="6" class="px-3 py-3 text-[#9A9A9A]">No trades simulated.</td></tr>
                  {/each}
                </tbody>
              </table>
            </div>
          </div>
        {:else}
          <div class="text-xs text-[#9A9A9A] mono p-4 bg-[#181818] border border-[#282828] rounded-[2px]">
            Select a strategy from the Walk-Forward Arena or dropdown above and click "Run Backtest".
          </div>
        {/if}
      </div>

    {:else}
      <!-- Portfolio, Risk & Models -->
      <div class="flex flex-col h-full p-4 gap-4 overflow-y-auto">
        {#if portfolio}
          <!-- Top Actions & KPI Row -->
          <div class="flex flex-wrap items-center justify-between gap-2">
            <h2 class="text-xs font-semibold uppercase tracking-wider text-white">Paper Account ({portfolio.account_id})</h2>
            <button
              disabled={csvDownloading}
              class="px-3 py-1.5 text-xs mono rounded-[2px] border border-[#535353] text-white hover:bg-[#242424] cursor-pointer disabled:opacity-50"
              onclick={handleDownloadCsv}
            >
              {csvDownloading ? 'Exporting…' : 'Export Ledger CSV'}
            </button>
          </div>

          <div class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2 mono">
            {#each [
              ['NAV Equity', formatIdr(portfolio.nav_idr)],
              ['Cash (RDN)', formatIdr(portfolio.cash_idr)],
              ['Realized P&L', formatIdr(portfolio.realized_pnl_idr)],
              ['Unrealized P&L', formatIdr(portfolio.unrealized_pnl_idr)],
              ['Total Return', `${portfolio.total_return_pct >= 0 ? '+' : ''}${portfolio.total_return_pct.toFixed(2)}%`],
            ] as [k, v]}
              <div class="bg-[#181818] border border-[#282828] p-3 rounded-[2px]">
                <div class="text-[10px] text-[#9A9A9A]">{k}</div>
                <div class="text-sm font-semibold text-white">{v}</div>
              </div>
            {/each}
          </div>

          <!-- Kill-Switch + Risk Status + Sector Exposure -->
          <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">
            <!-- Kill-Switch & Risk Bars -->
            <div class="lg:col-span-7 bg-[#181818] border border-[#282828] rounded-[2px] p-3 space-y-3">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[#282828] pb-2">
                <div class="flex items-center gap-2">
                  <span class="text-xs font-semibold uppercase tracking-wider text-white">Risk Gateway & Kill-Switch</span>
                  <span
                    class="px-1.5 py-0.5 text-[10px] mono font-bold rounded-[2px] {riskStatus?.kill_switch_active
                      ? 'bg-[#E22134] text-white'
                      : 'bg-[#1DB954] text-black'}"
                  >
                    {riskStatus?.kill_switch_active ? 'LOCKED' : 'ARMED'}
                  </span>
                </div>

                {#if !ksConfirming}
                  <button
                    class="px-3 py-1 text-xs mono font-semibold rounded-[2px] cursor-pointer {riskStatus?.kill_switch_active
                      ? 'bg-[#1DB954] text-black hover:bg-[#1ED760]'
                      : 'bg-[#E22134] text-white hover:opacity-90'}"
                    onclick={() => (ksConfirming = true)}
                  >
                    {riskStatus?.kill_switch_active ? 'Clear Kill-Switch' : 'Engage Kill-Switch'}
                  </button>
                {/if}
              </div>

              {#if ksConfirming}
                <div class="p-2.5 bg-[#121212] border border-[#E8B84B] rounded-[2px] space-y-2 mono text-xs">
                  <div class="text-[#E8B84B] font-semibold">
                    Confirm {riskStatus?.kill_switch_active ? 'CLEARING' : 'ENGAGING'} Kill-Switch
                  </div>
                  <input
                    bind:value={ksReason}
                    placeholder="Reason for audit log"
                    class="w-full bg-[#181818] border border-[#535353] rounded-[2px] px-2 py-1 text-white"
                  />
                  <div class="flex items-center gap-2">
                    <button
                      disabled={ksBusy}
                      class="px-3 py-1 font-bold rounded-[2px] cursor-pointer {riskStatus?.kill_switch_active
                        ? 'bg-[#1DB954] text-black'
                        : 'bg-[#E22134] text-white'}"
                      onclick={confirmKillSwitch}
                    >
                      {ksBusy ? 'Applying…' : 'Confirm'}
                    </button>
                    <button
                      class="px-3 py-1 rounded-[2px] border border-[#535353] text-[#B3B3B3] cursor-pointer"
                      onclick={() => (ksConfirming = false)}
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              {/if}

              {#if riskStatus}
                <div class="space-y-2.5 text-xs mono">
                  <div>
                    <div class="flex justify-between mb-1">
                      <span class="text-[#B3B3B3]">Drawdown vs Stop ({riskStatus.max_drawdown_stop.toFixed(1)}%)</span>
                      <span class={riskStatus.drawdown_pct <= riskStatus.max_drawdown_stop * 0.6 ? 'text-[#E22134]' : 'text-white'}>
                        {riskStatus.drawdown_pct.toFixed(2)}% / {riskStatus.max_drawdown_stop.toFixed(1)}%
                      </span>
                    </div>
                    <div class="h-2 bg-[#121212] rounded-[2px] overflow-hidden">
                      <div
                        class="h-full bg-[#E22134]"
                        style="width: {Math.min(100, Math.abs(riskStatus.drawdown_pct) / Math.max(1, Math.abs(riskStatus.max_drawdown_stop)) * 100).toFixed(1)}%"
                      ></div>
                    </div>
                  </div>

                  <div>
                    <div class="flex justify-between mb-1">
                      <span class="text-[#B3B3B3]">Daily P&L vs Limit ({riskStatus.daily_loss_limit.toFixed(1)}%)</span>
                      <span class="text-white">
                        {riskStatus.daily_pnl_pct.toFixed(2)}% / {riskStatus.daily_loss_limit.toFixed(1)}%
                      </span>
                    </div>
                    <div class="h-2 bg-[#121212] rounded-[2px] overflow-hidden">
                      <div
                        class="h-full bg-[#E8B84B]"
                        style="width: {Math.min(100, Math.abs(Math.min(0, riskStatus.daily_pnl_pct)) / Math.max(0.5, Math.abs(riskStatus.daily_loss_limit)) * 100).toFixed(1)}%"
                      ></div>
                    </div>
                  </div>
                </div>
              {/if}

              {#if portfolio.drift_alerts?.length}
                <div class="space-y-1 pt-1">
                  {#each portfolio.drift_alerts as alert}
                    <div class="px-2 py-1 text-xs mono rounded-[2px] bg-[#121212] border border-[#E8B84B] text-[#E8B84B]">
                      [{alert.severity}] {alert.code}: {alert.message}
                    </div>
                  {/each}
                </div>
              {/if}
            </div>

            <!-- Sector Exposure Bars -->
            <div class="lg:col-span-5 bg-[#181818] border border-[#282828] rounded-[2px] p-3">
              <div class="flex items-center justify-between border-b border-[#282828] pb-2 mb-2.5">
                <h3 class="text-xs font-semibold uppercase tracking-wider text-white">Sector Exposure</h3>
                <span class="text-[10px] mono text-[#9A9A9A]">CAP 30.0%</span>
              </div>
              {#if sectorExposures.length}
                <div class="space-y-2 text-xs mono">
                  {#each sectorExposures as sec}
                    <div>
                      <div class="flex justify-between mb-0.5">
                        <span class="text-[#B3B3B3]">{sec.sector}</span>
                        <span class={sec.weightPct > 30 ? 'text-[#E22134]' : 'text-white'}>{sec.weightPct.toFixed(1)}%</span>
                      </div>
                      <div class="h-1.5 bg-[#121212] rounded-[2px] overflow-hidden">
                        <div
                          class="h-full {sec.weightPct > 30 ? 'bg-[#E22134]' : 'bg-[#1DB954]'}"
                          style="width: {Math.min(100, (sec.weightPct / 30) * 100).toFixed(1)}%"
                        ></div>
                      </div>
                    </div>
                  {/each}
                </div>
              {:else}
                <p class="text-xs mono text-[#9A9A9A]">No open sector allocations.</p>
              {/if}
            </div>
          </div>

          <!-- Holdings Table -->
          <div class="bg-[#181818] border border-[#282828] rounded-[2px]">
            <div class="px-3 py-2 border-b border-[#282828] text-xs font-semibold uppercase text-white">Holdings</div>
            <div class="overflow-x-auto">
              <table class="w-full text-xs mono">
                <thead class="text-[#9A9A9A] border-b border-[#282828]">
                  <tr>
                    <th class="text-left px-3 py-2">Ticker</th>
                    <th class="text-right px-2 py-2">Lots</th>
                    <th class="text-right px-2 py-2">Avg Cost</th>
                    <th class="text-right px-2 py-2">Last</th>
                    <th class="text-right px-2 py-2">P&L (%)</th>
                    <th class="text-right px-2 py-2">Weight</th>
                    <th class="text-left px-3 py-2">Sector</th>
                  </tr>
                </thead>
                <tbody>
                  {#each portfolio.positions as p}
                    <tr class="border-b border-[#282828]">
                      <td class="px-3 py-1.5 text-white font-semibold">{p.ticker}</td>
                      <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{p.lots}</td>
                      <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{p.avg_price_idr.toFixed(0)}</td>
                      <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{p.last_price_idr.toFixed(0)}</td>
                      <td class="px-2 py-1.5 text-right {deltaColor(p.unrealized_pnl_pct)}">{p.unrealized_pnl_pct.toFixed(2)}%</td>
                      <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{p.weight_pct.toFixed(1)}%</td>
                      <td class="px-3 py-1.5 text-[#9A9A9A]">{p.sector}</td>
                    </tr>
                  {:else}
                    <tr><td colspan="7" class="px-3 py-3 text-[#9A9A9A]">No open positions.</td></tr>
                  {/each}
                </tbody>
              </table>
            </div>
          </div>

          <!-- Model Registry -->
          <div class="bg-[#181818] border border-[#282828] rounded-[2px]">
            <div class="px-3 py-2 border-b border-[#282828] flex flex-wrap items-center justify-between gap-2">
              <span class="text-xs font-semibold uppercase text-white">Model Registry</span>
              {#if modelMsg}<span class="text-xs mono text-[#1DB954]">{modelMsg}</span>{/if}
              {#if modelError}<span class="text-xs mono text-[#E22134]">{modelError}</span>{/if}
            </div>
            <div class="overflow-x-auto">
              <table class="w-full text-xs mono">
                <thead class="text-[#9A9A9A] border-b border-[#282828]">
                  <tr>
                    <th class="text-left px-3 py-2">Version</th>
                    <th class="text-left px-2 py-2">Type</th>
                    <th class="text-left px-2 py-2">Track</th>
                    <th class="text-left px-2 py-2">Stage</th>
                    <th class="text-right px-2 py-2">OOS F1</th>
                    <th class="text-right px-2 py-2">OOS AUC</th>
                    <th class="text-right px-3 py-2">Governance</th>
                  </tr>
                </thead>
                <tbody>
                  {#each models as m}
                    <tr class="border-b border-[#282828]">
                      <td class="px-3 py-1.5 text-white font-semibold">{m.version_id}</td>
                      <td class="px-2 py-1.5 text-[#B3B3B3]">{m.model_type}</td>
                      <td class="px-2 py-1.5">
                        <span
                          class="px-1.5 py-0.5 text-[10px] rounded-[2px] font-semibold {m.track === 'production'
                            ? 'bg-[#1DB954] text-black'
                            : 'bg-[#E8B84B] text-[#121212]'}"
                        >
                          {m.track.toUpperCase()}
                        </span>
                      </td>
                      <td class="px-2 py-1.5 text-[#B3B3B3]">{m.stage}</td>
                      <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{m.oos_f1_macro?.toFixed(3) ?? '-'}</td>
                      <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{m.oos_auc_ovr?.toFixed(3) ?? '-'}</td>
                      <td class="px-3 py-1.5 text-right space-x-1.5 whitespace-nowrap">
                        {#if m.track === 'research'}
                          <span class="px-2 py-0.5 text-[10px] font-bold rounded-[2px] bg-[#242424] border border-[#E8B84B] text-[#E8B84B]">
                            403 RESEARCH ONLY
                          </span>
                        {:else}
                          {#if m.stage !== 'production'}
                            <button
                              class="px-2 py-0.5 text-[11px] rounded-[2px] bg-[#1DB954] text-black font-semibold cursor-pointer hover:bg-[#1ED760]"
                              onclick={() => handlePromoteModel(m)}
                            >
                              Promote
                            </button>
                          {/if}
                          {#if m.stage !== 'archived'}
                            <button
                              class="px-2 py-0.5 text-[11px] rounded-[2px] border border-[#535353] text-[#B3B3B3] hover:text-white cursor-pointer"
                              onclick={() => handleArchiveModel(m)}
                            >
                              Archive
                            </button>
                          {/if}
                        {/if}
                      </td>
                    </tr>
                  {:else}
                    <tr><td colspan="7" class="px-3 py-3 text-[#9A9A9A]">No registered model artifacts.</td></tr>
                  {/each}
                </tbody>
              </table>
            </div>
          </div>

          <!-- Fills & Risk Audit Log -->
          <div class="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <div class="bg-[#181818] border border-[#282828] rounded-[2px]">
              <div class="px-3 py-2 border-b border-[#282828] text-xs font-semibold uppercase text-white">Recent Fills (Append-Only Ledger)</div>
              <div class="max-h-60 overflow-y-auto">
                <table class="w-full text-xs mono">
                  <thead class="sticky top-0 bg-[#181818] text-[#9A9A9A] border-b border-[#282828]">
                    <tr><th class="text-left px-3 py-1.5">Time</th><th class="text-left px-2 py-1.5">Ticker</th><th class="text-left px-2 py-1.5">Side</th><th class="text-right px-2 py-1.5">Shares</th><th class="text-right px-3 py-1.5">Exec Price</th></tr>
                  </thead>
                  <tbody>
                    {#each fills as fl}
                      <tr class="border-b border-[#282828]">
                        <td class="px-3 py-1 text-[#9A9A9A]">{fl.executed_at.slice(0, 19)}</td>
                        <td class="px-2 py-1 text-white">{fl.ticker}</td>
                        <td class="px-2 py-1 {fl.side === 'BUY' ? 'text-[#1DB954]' : 'text-[#E22134]'}">{fl.side}</td>
                        <td class="px-2 py-1 text-right text-[#B3B3B3]">{fl.quantity_shares}</td>
                        <td class="px-3 py-1 text-right text-[#B3B3B3]">Rp {(fl.execution_price_sen / 100).toFixed(0)}</td>
                      </tr>
                    {:else}
                      <tr><td colspan="5" class="px-3 py-3 text-[#9A9A9A]">No fills recorded yet.</td></tr>
                    {/each}
                  </tbody>
                </table>
              </div>
            </div>

            <div class="bg-[#181818] border border-[#282828] rounded-[2px]">
              <div class="px-3 py-2 border-b border-[#282828] text-xs font-semibold uppercase text-white">Risk Audit Log</div>
              <div class="max-h-60 overflow-y-auto">
                <table class="w-full text-xs mono">
                  <thead class="sticky top-0 bg-[#181818] text-[#9A9A9A] border-b border-[#282828]">
                    <tr><th class="text-left px-3 py-1.5">Time</th><th class="text-left px-2 py-1.5">Severity</th><th class="text-left px-2 py-1.5">Event</th><th class="text-left px-3 py-1.5">Details</th></tr>
                  </thead>
                  <tbody>
                    {#each riskStatus?.recent_events ?? [] as ev}
                      <tr class="border-b border-[#282828]">
                        <td class="px-3 py-1 text-[#9A9A9A]">{ev.created_at.slice(0, 19)}</td>
                        <td class="px-2 py-1 {ev.severity === 'CRITICAL' ? 'text-[#E22134]' : ev.severity === 'WARNING' ? 'text-[#E8B84B]' : 'text-[#1DB954]'}">
                          {ev.severity}
                        </td>
                        <td class="px-2 py-1 text-white">{ev.event_type}</td>
                        <td class="px-3 py-1 text-[#B3B3B3] max-w-[200px] truncate" title={ev.details_json}>{ev.details_json}</td>
                      </tr>
                    {:else}
                      <tr><td colspan="4" class="px-3 py-3 text-[#9A9A9A]">No risk audit events recorded.</td></tr>
                    {/each}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        {:else if portfolioLoading}
          <div class="text-xs text-[#9A9A9A] mono">Loading portfolio...</div>
        {:else}
          <div class="text-xs text-[#9A9A9A] mono">Open via `folium ui` to attach ephemeral session cookie.</div>
        {/if}
      </div>
    {/if}
  </main>
</div>
