<script lang="ts">
  import { onMount, tick } from 'svelte';
  import {
    createChart,
    CandlestickSeries,
    HistogramSeries,
    AreaSeries,
    LineSeries,
    type IChartApi,
  } from 'lightweight-charts';

  type View = 'chart' | 'scanner' | 'backtest' | 'portfolio';

  let activeView = $state<View>('chart');
  let health = $state<any>(null);
  let snapMeta = $state<any>({ available: false });
  let screenerRows = $state<any[]>([]);
  let inIdx500 = $state(true);
  let macroRows = $state<any[]>([]);
  let tickers = $state<string[]>([]);
  let activeTicker = $state('BBCA.JK');
  let inspectData = $state<any>(null);
  let portfolio = $state<any>(null);
  let fills = $state<any[]>([]);
  let backtest = $state<any>(null);
  let btRunning = $state(false);
  let tickerSearch = $state('');

  // Order ticket state (fail-closed)
  let orderSide = $state<'BUY' | 'SELL'>('BUY');
  let orderLots = $state(1);
  let orderPrice = $state(9000);
  let orderModelId = $state<string | null>(null);
  let orderLockedResearch = $state(false);
  let orderPreview = $state<any>(null);
  let orderMsg = $state('');

  let chartContainer: HTMLDivElement | null = $state(null);
  let eqContainer: HTMLDivElement | null = $state(null);
  let ddContainer: HTMLDivElement | null = $state(null);
  let searchInput: HTMLInputElement | null = $state(null);

  const lastBar = $derived(
    inspectData?.ohlcv?.length ? inspectData.ohlcv[inspectData.ohlcv.length - 1] : null,
  );
  const currentKsei = $derived.by(() => {
    const arr = inspectData?.ksei_history ?? [];
    return arr.length ? arr[arr.length - 1] : null;
  });
  const currentKseiSpread = $derived((currentKsei?.smart_vs_retail_d3m ?? 0) * 100);
  const currentMacro = $derived(macroRows.length ? macroRows[macroRows.length - 1] : null);
  const fundamentals = $derived(inspectData?.fundamentals ?? null);

  let mainChart: IChartApi | null = null;
  let eqChart: IChartApi | null = null;
  let ddChart: IChartApi | null = null;

  async function apiGet(url: string) {
    const r = await fetch(url, { credentials: 'include' });
    if (!r.ok) throw new Error(`${r.status} ${url}`);
    return r.json();
  }

  async function apiPost(url: string, body: any) {
    const r = await fetch(url, {
      method: 'POST',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await r.json().catch(() => ({}));
    return { ok: r.ok, status: r.status, data };
  }

  async function loadAll() {
    try {
      health = await apiGet('/health');
      snapMeta = await apiGet('/api/v1/snapshot/meta');
      const mRes = await apiGet('/api/v1/snapshot/macro?days=30');
      macroRows = mRes.rows ?? [];
      await loadScreener();
    } catch (e) {
      console.error('snapshot load err', e);
    }
    try {
      const tRes = await apiGet('/api/v1/data/tickers');
      tickers = tRes.tickers ?? [];
      if (!tickers.includes(activeTicker) && tickers.length > 0) {
        activeTicker = tickers[0];
      }
      await loadInspect(activeTicker);
      await loadPortfolio();
    } catch {
      // Unauthenticated preview gracefully shows public snapshot
    }
  }

  async function loadScreener() {
    const res = await apiGet(`/api/v1/snapshot/screener?in_idx500=${inIdx500}&limit=80`);
    screenerRows = res.rows ?? [];
  }

  async function loadInspect(symbol: string) {
    activeTicker = symbol;
    try {
      inspectData = await apiGet(`/api/v1/data/inspect/${encodeURIComponent(symbol)}?limit=180`);
      const lastBar = inspectData?.ohlcv?.[inspectData.ohlcv.length - 1];
      if (lastBar) orderPrice = Math.round(lastBar.close);
      orderPreview = null;
      await tick();
      renderMainChart();
    } catch {
      // ignore
    }
  }

  async function loadPortfolio() {
    portfolio = await apiGet('/api/v1/portfolio/summary');
    const fRes = await apiGet('/api/v1/portfolio/fills?limit=30');
    fills = fRes.fills ?? [];
  }

  async function runBacktest() {
    btRunning = true;
    try {
      const res = await apiPost('/api/v1/backtest', {});
      if (res.ok) {
        backtest = res.data;
        await tick();
        renderBacktestCharts();
      }
    } finally {
      btRunning = false;
    }
  }

  async function previewOrder() {
    if (orderLockedResearch) {
      orderMsg = 'Research track: replay only (blocked)';
      return;
    }
    orderMsg = '';
    const res = await apiPost('/api/v1/orders/preview', {
      ticker: activeTicker,
      side: orderSide,
      lots: Number(orderLots),
      price_idr: Number(orderPrice),
      model_version_id: orderModelId,
    });
    if (!res.ok) {
      orderPreview = null;
      orderMsg = res.data?.error ?? `HTTP ${res.status}`;
      return;
    }
    orderPreview = res.data;
    orderMsg =
      res.data.verdict === 'APPROVED'
        ? 'APPROVED — ready to submit'
        : `REJECTED: ${(res.data.reasons ?? []).join('; ')}`;
  }

  async function submitOrder() {
    if (!orderPreview?.preview_token || orderLockedResearch) return;
    const res = await apiPost('/api/v1/orders', {
      ticker: activeTicker,
      side: orderSide,
      lots: Number(orderLots),
      price_idr: Number(orderPrice),
      preview_token: orderPreview.preview_token,
      idempotency_key: crypto.randomUUID(),
      model_version_id: orderModelId,
    });
    if (res.ok) {
      orderMsg = `FILLED ${res.data.side} ${res.data.ticker} ${res.data.quantity_shares} sh`;
      orderPreview = null;
      await loadPortfolio();
    } else {
      orderMsg = res.data?.error ?? `HTTP ${res.status}`;
    }
  }

  function selectScreenerRow(row: any) {
    activeTicker = row.symbol;
    orderPrice = Math.round(row.close_idr);
    orderPreview = null;
    if (row.research_model_id) {
      orderLockedResearch = true;
      orderModelId = row.research_model_id;
      orderMsg = 'Research track: replay only';
    } else {
      orderLockedResearch = false;
      orderModelId = null;
      orderMsg = '';
    }
  }

  function renderMainChart() {
    if (!chartContainer || !inspectData?.ohlcv?.length) return;
    if (mainChart) {
      mainChart.remove();
      mainChart = null;
    }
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
      width: chartContainer.clientWidth,
      height: Math.max(260, chartContainer.clientHeight),
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: '#1DB954',
      downColor: '#E22134',
      borderUpColor: '#1DB954',
      borderDownColor: '#E22134',
      wickUpColor: '#1DB954',
      wickDownColor: '#E22134',
    });

    const volSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: 'volume' },
      priceScaleId: '',
    });
    volSeries.priceScale().applyOptions({ scaleMargins: { top: 0.8, bottom: 0 } });

    const bars = inspectData.ohlcv;
    candleSeries.setData(
      bars.map((b: any) => ({
        time: b.date,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      })),
    );
    volSeries.setData(
      bars.map((b: any) => ({
        time: b.date,
        value: b.volume,
        color: b.close >= b.open ? 'rgba(29,185,84,0.35)' : 'rgba(226,33,52,0.35)',
      })),
    );
    chart.timeScale().fitContent();
    mainChart = chart;
  }

  function renderBacktestCharts() {
    if (!backtest?.equity_curve?.length) return;
    if (eqContainer) {
      if (eqChart) eqChart.remove();
      eqChart = createChart(eqContainer, {
        layout: { background: { color: '#121212' }, textColor: '#B3B3B3' },
        grid: { vertLines: { color: '#282828' }, horzLines: { color: '#282828' } },
        width: eqContainer.clientWidth,
        height: 240,
      });
      const ls = eqChart.addSeries(LineSeries, { color: '#1DB954', lineWidth: 2 });
      ls.setData(backtest.equity_curve.map((p: any) => ({ time: p.date, value: p.equity_idr })));
      eqChart.timeScale().fitContent();
    }
    if (ddContainer) {
      if (ddChart) ddChart.remove();
      ddChart = createChart(ddContainer, {
        layout: { background: { color: '#121212' }, textColor: '#B3B3B3' },
        grid: { vertLines: { color: '#282828' }, horzLines: { color: '#282828' } },
        width: ddContainer.clientWidth,
        height: 150,
      });
      const area = ddChart.addSeries(AreaSeries, {
        lineColor: '#E22134',
        topColor: 'rgba(226,33,52,0.35)',
        bottomColor: 'rgba(226,33,52,0.02)',
      });
      area.setData(backtest.equity_curve.map((p: any) => ({ time: p.date, value: p.drawdown_pct })));
      ddChart.timeScale().fitContent();
    }
  }

  function toPct(val: number | null | undefined): number {
    return (val ?? 0) * 100;
  }

  function deltaColor(pct: number): string {
    return pct >= 0 ? 'text-[#1DB954]' : 'text-[#E22134]';
  }

  function formatDeltaPct(pct: number, decimals: number): string {
    return `${pct >= 0 ? '▲' : '▼'} ${pct >= 0 ? '+' : ''}${pct.toFixed(decimals)}%`;
  }

  function switchView(view: View) {
    activeView = view;
    if (view === 'chart') tick().then(renderMainChart);
    if (view === 'backtest' && backtest) tick().then(renderBacktestCharts);
    if (view === 'portfolio') loadPortfolio();
  }

  onMount(() => {
    loadAll();
    const onResize = () => {
      if (mainChart && chartContainer) mainChart.resize(chartContainer.clientWidth, Math.max(260, chartContainer.clientHeight));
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
      if (event.key === '1') switchView('chart');
      else if (event.key === '2') switchView('scanner');
      else if (event.key === '3') switchView('backtest');
      else if (event.key === '4') switchView('portfolio');
      else if (event.key === '/') {
        event.preventDefault();
        searchInput?.focus();
      }
    };
    window.addEventListener('resize', onResize);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('resize', onResize);
      window.removeEventListener('keydown', onKeyDown);
    };
  });
</script>

<div class="flex flex-col h-[100dvh] bg-[#121212] text-white overflow-hidden">
  <!-- 40px Command Bar -->
  <header class="h-[40px] shrink-0 flex items-center justify-between px-3 bg-[#181818] border-b border-[#282828]">
    <div class="flex items-center gap-3">
      <span class="font-bold tracking-wider text-sm text-[#1DB954] mono">FOLIUM</span>
      <nav class="flex items-center gap-1">
        {#each [['chart', '1 Chart'], ['scanner', '2 Scanner'], ['backtest', '3 Backtest'], ['portfolio', '4 Portfolio']] as [id, label]}
          <button
            class="px-2.5 py-1 text-xs rounded-[2px] cursor-pointer transition-colors {activeView === id
              ? 'bg-[#1DB954] text-black font-semibold'
              : 'text-[#B3B3B3] hover:text-white hover:bg-[#242424]'}"
            onclick={() => switchView(id as View)}
          >
            {label}
          </button>
        {/each}
      </nav>
    </div>

    <div class="flex items-center gap-3 text-xs mono">
      <form
        onsubmit={(e) => {
          e.preventDefault();
          const t = tickerSearch.trim().toUpperCase();
          if (t) {
            const sym = t.endsWith('.JK') ? t : `${t}.JK`;
            activeView = 'chart';
            loadInspect(sym);
            tickerSearch = '';
          }
        }}
      >
        <input
          bind:this={searchInput}
          bind:value={tickerSearch}
          placeholder="Jump ticker (e.g. BBCA)"
          class="bg-[#121212] border border-[#282828] rounded-[2px] px-2 py-0.5 text-xs text-white placeholder-[#727272] w-40"
        />
      </form>
      {#if health}
        <span class="flex items-center gap-1.5 text-[#B3B3B3]">
          <span class="inline-block w-2 h-2 rounded-full {health.jats_open ? 'bg-[#1DB954]' : 'bg-[#727272]'}"></span>
          {health.jats_label}
        </span>
        <span class="text-[#727272]">{health.clock_wib}</span>
      {/if}
    </div>
  </header>

  <!-- 26px Ticker Tape -->
  <div class="h-[26px] shrink-0 flex items-center gap-5 px-3 bg-[#121212] border-b border-[#282828] text-[11px] mono overflow-x-auto whitespace-nowrap">
    {#if currentMacro}
      <span class="text-[#727272]">USD/IDR <span class="text-[#B3B3B3]">{currentMacro.usdidr_mid?.toFixed(0) ?? '—'}</span></span>
      <span class="px-1.5 py-0.5 rounded-[2px] bg-[#E8B84B] text-[#121212] font-semibold">REGIME {currentMacro.regime_tag ?? 'NEUTRAL'}</span>
    {/if}
    {#each screenerRows.slice(0, 6) as r}
      <button class="cursor-pointer hover:underline" onclick={() => { activeView = 'chart'; loadInspect(r.symbol); }}>
        <span class="text-white font-semibold">{r.symbol}</span>
        <span class="text-[#B3B3B3] ml-1">{r.close_idr?.toFixed(0)}</span>
        <span class="ml-1 {deltaColor(toPct(r.ret_20d))}">{formatDeltaPct(toPct(r.ret_20d), 1)}</span>
      </button>
    {/each}
  </div>

  <!-- Workspace -->
  <main class="flex-1 min-h-0 overflow-hidden">
    {#if activeView === 'chart'}
      <div class="grid grid-cols-12 h-full">
        <section class="col-span-9 flex flex-col border-r border-[#282828] min-h-0">
          <div class="px-3 py-2 bg-[#181818] border-b border-[#282828] flex items-center justify-between">
            <div class="mono text-sm flex items-center gap-3">
              <span class="font-bold text-white">{activeTicker}</span>
              {#if lastBar}
                <span class="text-[#B3B3B3]">Rp {lastBar.close?.toLocaleString('en-US', { maximumFractionDigits: 0 })}</span>
              {/if}
              {#if inspectData?.ml_model_id}
                <span class="px-1.5 py-0.5 text-[10px] rounded-[2px] bg-[#1DB954] text-black font-semibold">● LIVE {inspectData.ml_model_id}</span>
              {/if}
            </div>
            <span class="px-1.5 py-0.5 text-[10px] mono rounded-[2px] bg-[#E8B84B] text-[#121212] font-semibold">
              ⚠ RESEARCH AS-OF {snapMeta.data_as_of ?? '2026-12-28'}
            </span>
          </div>

          <div class="flex-1 min-h-0" bind:this={chartContainer}></div>

          <!-- KSEI Smart-Money vs Retail Divergence Ribbon -->
          <div class="px-3 py-2 bg-[#181818] border-t border-[#282828] mono text-xs flex items-center justify-between">
            {#if currentKsei}
              <div class="flex items-center gap-4">
                <span class="text-[#727272]">KSEI 3M Δ (PIT {currentKsei.avail_date})</span>
                <span class="text-[#B3B3B3]">FOREIGN 3M {((currentKsei.foreign_d3m ?? 0) * 100).toFixed(2)}%</span>
                <span class="text-[#B3B3B3]">RETAIL {(currentKsei.local_retail_pct * 100).toFixed(2)}%</span>
              </div>
              <div class="font-semibold {deltaColor(currentKseiSpread)}">
                SPREAD {formatDeltaPct(currentKseiSpread, 2)}
              </div>
            {:else}
              <span class="text-[#727272]">— No KSEI snapshot rows for {activeTicker}</span>
            {/if}
          </div>
        </section>

        <aside class="col-span-3 flex flex-col min-h-0 bg-[#181818]">
          <div class="p-3 border-b border-[#282828]">
            <h2 class="text-[11px] uppercase tracking-wider text-[#727272] mb-2">Watchlist</h2>
            <div class="space-y-1 max-h-60 overflow-y-auto mono text-xs">
              {#each tickers.slice(0, 20) as tk}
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
          </div>

          <div class="p-3 flex-1 overflow-y-auto">
            <h2 class="text-[11px] uppercase tracking-wider text-[#727272] mb-2">Fundamentals & Evidence</h2>
            {#if fundamentals}
              <div class="grid grid-cols-2 gap-y-1.5 text-xs mono mb-3">
                <span class="text-[#727272]">Sector</span><span class="text-right text-white">{fundamentals.sector ?? 'Unclassified'}</span>
                <span class="text-[#727272]">P/E</span><span class="text-right text-[#B3B3B3]">{fundamentals.pe?.toFixed(1) ?? '—'}x</span>
                <span class="text-[#727272]">P/B</span><span class="text-right text-[#B3B3B3]">{fundamentals.pb?.toFixed(1) ?? '—'}x</span>
                <span class="text-[#727272]">ROE</span><span class="text-right text-[#1DB954]">{fundamentals.roe ? `${(fundamentals.roe * 100).toFixed(1)}%` : '—'}</span>
                <span class="text-[#727272]">D/E</span><span class="text-right text-[#B3B3B3]">{fundamentals.der?.toFixed(2) ?? '—'}</span>
              </div>
            {:else}
              <p class="text-xs text-[#727272] mb-3">— No local fundamentals row</p>
            {/if}
            {#if inspectData?.ml_probs}
              <div class="p-2 bg-[#121212] border border-[#282828] rounded-[2px] text-xs mono space-y-1 mb-3">
                <div class="text-[#727272] text-[10px]">PRODUCTION ONNX PROBS (5D)</div>
                <div class="flex justify-between"><span>PROFIT</span><span class="text-[#1DB954]">{(inspectData.ml_probs[2] * 100).toFixed(1)}%</span></div>
                <div class="flex justify-between"><span>NEUTRAL</span><span class="text-[#B3B3B3]">{(inspectData.ml_probs[1] * 100).toFixed(1)}%</span></div>
                <div class="flex justify-between"><span>LOSS</span><span class="text-[#E22134]">{(inspectData.ml_probs[0] * 100).toFixed(1)}%</span></div>
              </div>
            {/if}
            <p class="text-[11px] text-[#727272] border-t border-[#282828] pt-2">
              Simulasi sudut pandang. Bukan nasihat investasi.
            </p>
          </div>
        </aside>
      </div>

    {:else if activeView === 'scanner'}
      <div class="grid grid-cols-12 h-full">
        <section class="col-span-8 flex flex-col border-r border-[#282828] min-h-0">
          <div class="px-3 py-2 bg-[#181818] border-b border-[#282828] flex items-center justify-between">
            <div class="flex items-center gap-3">
              <h2 class="text-xs font-semibold uppercase tracking-wider text-white">IDX PIT Multi-Factor Screener</h2>
              <button
                class="px-2 py-0.5 text-[11px] mono rounded-[2px] border border-[#535353] cursor-pointer text-[#B3B3B3] hover:text-white"
                onclick={() => { inIdx500 = !inIdx500; loadScreener(); }}
              >
                {inIdx500 ? 'IDX500 ONLY' : 'ALL IDX'}
              </button>
            </div>
            <span class="px-1.5 py-0.5 text-[10px] mono rounded-[2px] bg-[#E8B84B] text-[#121212] font-semibold">
              ⚠ RESEARCH AS-OF {snapMeta.data_as_of ?? '2026-12-28'}
            </span>
          </div>

          <div class="flex-1 overflow-y-auto">
            <table class="w-full text-xs mono border-collapse">
              <thead class="sticky top-0 bg-[#181818] border-b border-[#282828] text-[#727272]">
                <tr>
                  <th class="text-left px-3 py-2">Ticker</th>
                  <th class="text-right px-2 py-2">Close</th>
                  <th class="text-right px-2 py-2">Rank</th>
                  <th class="text-right px-2 py-2">ROE</th>
                  <th class="text-right px-2 py-2">RevYoY</th>
                  <th class="text-right px-2 py-2">KSEI 3M</th>
                  <th class="text-right px-2 py-2">EYld</th>
                  <th class="text-left px-3 py-2">Flags</th>
                </tr>
              </thead>
              <tbody>
                {#each screenerRows as r, idx}
                  <tr
                    class="cursor-pointer border-b border-[#282828] {activeTicker === r.symbol
                      ? 'bg-[#242424] border-l-2 border-l-[#1DB954]'
                      : idx % 2 === 0 ? 'bg-[#181818]' : 'bg-[#121212]'} hover:bg-[#242424]"
                    onclick={() => selectScreenerRow(r)}
                  >
                    <td class="px-3 py-1.5 font-semibold text-white">{r.symbol}</td>
                    <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{r.close_idr?.toFixed(0)}</td>
                    <td class="px-2 py-1.5 text-right text-[#1DB954]">{r.factor_rank_pct?.toFixed(1) ?? '—'}</td>
                    <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{r.roe_ann != null ? `${(r.roe_ann * 100).toFixed(1)}%` : '—'}</td>
                    <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{r.rev_yoy != null ? `${(r.rev_yoy * 100).toFixed(1)}%` : '—'}</td>
                    <td class="px-2 py-1.5 text-right {deltaColor(toPct(r.smart_vs_retail_d3m))}">
                      {r.smart_vs_retail_d3m != null ? formatDeltaPct(toPct(r.smart_vs_retail_d3m), 2) : '—'}
                    </td>
                    <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{r.earnings_yield_pit != null ? `${(r.earnings_yield_pit * 100).toFixed(1)}%` : '—'}</td>
                    <td class="px-3 py-1.5">
                      {#if r.currency_switched}<span class="px-1 mr-1 rounded-[2px] bg-[#E8B84B] text-[#121212] text-[10px] font-semibold">FX</span>{/if}
                      {#if r.revenue_quarantined}<span class="px-1 mr-1 rounded-[2px] bg-[#E22134] text-white text-[10px] font-semibold">Q!</span>{/if}
                      {#if r.ey_quarantined}<span class="px-1 mr-1 rounded-[2px] bg-[#E22134] text-white text-[10px] font-semibold">EY!</span>{/if}
                      {#if r.avail_source === 'statutory_lag'}<span class="px-1 rounded-[2px] bg-[#282828] text-[#B3B3B3] text-[10px]">ST</span>{/if}
                      {#if !r.currency_switched && !r.revenue_quarantined && !r.ey_quarantined && r.avail_source !== 'statutory_lag'}<span class="text-[#727272]">—</span>{/if}
                    </td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
        </section>

        <!-- Docked Fail-Closed Order Ticket -->
        <aside class="col-span-4 p-4 bg-[#181818] overflow-y-auto flex flex-col gap-3">
          <div class="flex items-center justify-between border-b border-[#282828] pb-2">
            <h3 class="text-xs font-semibold uppercase tracking-wider text-white">IDX Order Ticket (Paper)</h3>
            <span class="text-[10px] mono text-[#727272]">FAIL-CLOSED</span>
          </div>

          <div class="grid grid-cols-2 gap-2">
            <button
              class="py-1.5 text-xs font-semibold rounded-[2px] cursor-pointer {orderSide === 'BUY' ? 'bg-[#1DB954] text-black' : 'bg-[#242424] text-[#B3B3B3]'}"
              onclick={() => { orderSide = 'BUY'; orderPreview = null; }}
            >BUY</button>
            <button
              class="py-1.5 text-xs font-semibold rounded-[2px] cursor-pointer {orderSide === 'SELL' ? 'bg-[#E22134] text-white' : 'bg-[#242424] text-[#B3B3B3]'}"
              onclick={() => { orderSide = 'SELL'; orderPreview = null; }}
            >SELL</button>
          </div>

          <label class="text-xs text-[#B3B3B3] block">Ticker
            <input bind:value={activeTicker} class="mt-1 w-full bg-[#121212] border border-[#282828] rounded-[2px] px-2 py-1.5 mono text-white" />
          </label>
          <label class="text-xs text-[#B3B3B3] block">Lots (1 lot = 100 shares)
            <input type="number" min="1" bind:value={orderLots} oninput={() => (orderPreview = null)} class="mt-1 w-full bg-[#121212] border border-[#282828] rounded-[2px] px-2 py-1.5 mono text-white" />
          </label>
          <label class="text-xs text-[#B3B3B3] block">Price (IDR)
            <input type="number" min="1" bind:value={orderPrice} oninput={() => (orderPreview = null)} class="mt-1 w-full bg-[#121212] border border-[#282828] rounded-[2px] px-2 py-1.5 mono text-white" />
          </label>

          <button
            class="w-full py-2 text-xs font-semibold rounded-[2px] border border-[#535353] text-white hover:bg-[#242424] cursor-pointer"
            onclick={previewOrder}
          >Preview Pre-Trade Risk</button>

          {#if orderPreview}
            <div class="p-3 bg-[#121212] border border-[#282828] rounded-[2px] text-xs mono space-y-1">
              <div class="flex justify-between">
                <span class="text-[#727272]">Verdict</span>
                <span class={orderPreview.verdict === 'APPROVED' ? 'text-[#1DB954] font-bold' : 'text-[#E22134] font-bold'}>{orderPreview.verdict}</span>
              </div>
              <div class="flex justify-between"><span>Exec Price</span><span>Rp {orderPreview.execution_price_idr?.toFixed(0)}</span></div>
              <div class="flex justify-between"><span>Commission</span><span>Rp {orderPreview.commission_idr?.toFixed(0)}</span></div>
              <div class="flex justify-between"><span>Cash Impact</span><span>Rp {orderPreview.cash_impact_idr?.toFixed(0)}</span></div>
              <div class="flex justify-between"><span>Pos Weight</span><span>{orderPreview.post_trade_position_pct?.toFixed(1)}%</span></div>
            </div>
          {/if}

          {#if orderMsg}
            <p class="text-xs mono {orderLockedResearch ? 'text-[#E8B84B]' : 'text-[#B3B3B3]'}">{orderMsg}</p>
          {/if}

          <button
            disabled={orderLockedResearch || orderPreview?.verdict !== 'APPROVED'}
            class="w-full py-2 text-xs font-bold rounded-[2px] bg-[#1DB954] text-black disabled:opacity-40 disabled:cursor-not-allowed hover:bg-[#1ED760] cursor-pointer"
            onclick={submitOrder}
          >
            {orderLockedResearch ? 'Research track: replay only' : 'Submit Order'}
          </button>

          <p class="text-[11px] text-[#727272] mt-auto border-t border-[#282828] pt-2">
            Simulasi sudut pandang. Bukan nasihat investasi.
          </p>
        </aside>
      </div>

    {:else if activeView === 'backtest'}
      <div class="flex flex-col h-full p-4 gap-3 overflow-y-auto">
        <div class="flex items-center justify-between bg-[#181818] border border-[#282828] p-3 rounded-[2px]">
          <div class="mono text-xs text-[#B3B3B3]">Momentum Baseline · Real OHLCV from ihsg_trading.db · Single-slippage IDX costs</div>
          <button
            class="px-4 py-1.5 text-xs font-bold rounded-[2px] bg-[#1DB954] text-black hover:bg-[#1ED760] cursor-pointer"
            onclick={runBacktest}
          >{btRunning ? 'Running…' : 'Run Backtest'}</button>
        </div>
        {#if backtest}
          <div class="grid grid-cols-6 gap-2 mono">
            {#each [
              ['Total Ret', `${backtest.metrics.total_return_pct.toFixed(2)}%`],
              ['CAGR', `${backtest.metrics.cagr_pct.toFixed(2)}%`],
              ['Sharpe', backtest.metrics.sharpe_ratio.toFixed(2)],
              ['Sortino', backtest.metrics.sortino_ratio.toFixed(2)],
              ['Max DD', `${backtest.metrics.max_drawdown_pct.toFixed(2)}%`],
              ['Trades', `${backtest.metrics.n_trades}`],
            ] as [k, v]}
              <div class="bg-[#181818] border border-[#282828] p-2.5 rounded-[2px]">
                <div class="text-[10px] text-[#727272]">{k}</div>
                <div class="text-sm font-semibold text-white">{v}</div>
              </div>
            {/each}
          </div>
          <div class="bg-[#181818] border border-[#282828] p-2 rounded-[2px]" bind:this={eqContainer}></div>
          <div class="bg-[#181818] border border-[#282828] p-2 rounded-[2px]" bind:this={ddContainer}></div>
        {:else}
          <div class="text-xs text-[#727272] mono p-4 bg-[#181818] border border-[#282828] rounded-[2px]">
            Click "Run Backtest" to compute real equity and underwater drawdown curves.
          </div>
        {/if}
      </div>

    {:else}
      <div class="flex flex-col h-full p-4 gap-4 overflow-y-auto">
        {#if portfolio}
          <div class="grid grid-cols-5 gap-2 mono">
            {#each [
              ['NAV Equity', `Rp ${portfolio.nav_idr.toLocaleString('en-US', { maximumFractionDigits: 0 })}`],
              ['Cash (RDN)', `Rp ${portfolio.cash_idr.toLocaleString('en-US', { maximumFractionDigits: 0 })}`],
              ['Realized P&L', `Rp ${portfolio.realized_pnl_idr.toLocaleString('en-US', { maximumFractionDigits: 0 })}`],
              ['Unrealized P&L', `Rp ${portfolio.unrealized_pnl_idr.toLocaleString('en-US', { maximumFractionDigits: 0 })}`],
              ['Total Return', `${portfolio.total_return_pct >= 0 ? '+' : ''}${portfolio.total_return_pct.toFixed(2)}%`],
            ] as [k, v]}
              <div class="bg-[#181818] border border-[#282828] p-3 rounded-[2px]">
                <div class="text-[10px] text-[#727272]">{k}</div>
                <div class="text-sm font-semibold text-white">{v}</div>
              </div>
            {/each}
          </div>

          <div class="bg-[#181818] border border-[#282828] rounded-[2px]">
            <div class="px-3 py-2 border-b border-[#282828] text-xs font-semibold uppercase text-white">Holdings</div>
            <table class="w-full text-xs mono">
              <thead class="text-[#727272] border-b border-[#282828]">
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
                    <td class="px-2 py-1.5 text-right {p.unrealized_pnl_pct >= 0 ? 'text-[#1DB954]' : 'text-[#E22134]'}">{p.unrealized_pnl_pct.toFixed(2)}%</td>
                    <td class="px-2 py-1.5 text-right text-[#B3B3B3]">{p.weight_pct.toFixed(1)}%</td>
                    <td class="px-3 py-1.5 text-[#727272]">{p.sector}</td>
                  </tr>
                {:else}
                  <tr><td colspan="7" class="px-3 py-3 text-[#727272]">— No open positions</td></tr>
                {/each}
              </tbody>
            </table>
          </div>

          <div class="bg-[#181818] border border-[#282828] rounded-[2px]">
            <div class="px-3 py-2 border-b border-[#282828] text-xs font-semibold uppercase text-white">Recent Fills (Append-Only Ledger)</div>
            <table class="w-full text-xs mono">
              <thead class="text-[#727272] border-b border-[#282828]">
                <tr><th class="text-left px-3 py-1.5">Time</th><th class="text-left px-2 py-1.5">Ticker</th><th class="text-left px-2 py-1.5">Side</th><th class="text-right px-2 py-1.5">Shares</th><th class="text-right px-3 py-1.5">Exec Price</th></tr>
              </thead>
              <tbody>
                {#each fills as fl}
                  <tr class="border-b border-[#282828]">
                    <td class="px-3 py-1 text-[#727272]">{fl.executed_at.slice(0, 19)}</td>
                    <td class="px-2 py-1 text-white">{fl.ticker}</td>
                    <td class="px-2 py-1 {fl.side === 'BUY' ? 'text-[#1DB954]' : 'text-[#E22134]'}">{fl.side}</td>
                    <td class="px-2 py-1 text-right text-[#B3B3B3]">{fl.quantity_shares}</td>
                    <td class="px-3 py-1 text-right text-[#B3B3B3]">Rp {(fl.execution_price_sen / 100).toFixed(0)}</td>
                  </tr>
                {:else}
                  <tr><td colspan="5" class="px-3 py-3 text-[#727272]">— No fills recorded yet</td></tr>
                {/each}
              </tbody>
            </table>
          </div>
        {:else}
          <div class="text-xs text-[#727272] mono">Open via `folium ui` to attach ephemeral session cookie.</div>
        {/if}
      </div>
    {/if}
  </main>
</div>
