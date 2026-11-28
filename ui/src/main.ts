import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
  type McpUiHostContext,
} from '@modelcontextprotocol/ext-apps';

type TabKey = 'overview' | 'graph' | 'rag_memory' | 'lab';

interface GpuInfo {
  name?: string;
  compute_cap?: string;
  sm_arch?: string;
  temperature_c?: number | null;
  utilization_pct?: number | null;
  total_mb?: number;
  used_mb?: number;
  free_mb?: number;
  available?: boolean;
}

interface DashboardState {
  tab: TabKey;
  status: any;
  project: string;
  symbolQuery: string;
  direction: string;
  depth: number;
  subgraph: any;
  selectedNode: any;
  ragQuery: string;
  ragCollection: string;
  ragMode: string;
  ragResults: any[];
  memQuery: string;
  episodes: any[];
  labRuns: any[];
  toast: string;
  busy: boolean;
}

const PASS_SCHEMA = {
  '~standard': {
    version: 1 as const,
    vendor: 'local-ai-mcp',
    validate: (value: unknown) => ({
      value: (value ?? {}) as { isError?: boolean },
    }),
  },
};

const app = new App({ name: 'Local AI Lab', version: '0.2.0' }, {});

const state: DashboardState = {
  tab: 'overview',
  status: null,
  project: '',
  symbolQuery: '',
  direction: 'both',
  depth: 2,
  subgraph: null,
  selectedNode: null,
  ragQuery: '',
  ragCollection: '',
  ragMode: 'hybrid',
  ragResults: [],
  memQuery: '',
  episodes: [],
  labRuns: [],
  toast: '',
  busy: false,
};

function esc(v: unknown): string {
  return String(v ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function toFileUri(absPath: string): string {
  const norm = absPath.replace(/\\/g, '/');
  if (/^[A-Za-z]:\//.test(norm)) {
    return 'file:///' + norm.split('/').map((seg, i) => (i === 0 ? seg : encodeURIComponent(seg))).join('/');
  }
  return 'file://' + norm.split('/').map((seg) => encodeURIComponent(seg)).join('/');
}

function parseToolPayload(result: any): any {
  if (!result) return null;
  if (result.structuredContent && typeof result.structuredContent === 'object') {
    return result.structuredContent;
  }
  const blocks = Array.isArray(result.content) ? result.content : [];
  for (const b of blocks) {
    if (b?.type === 'text' && typeof b.text === 'string') {
      try {
        return JSON.parse(b.text);
      } catch {
        return { text: b.text };
      }
    }
  }
  return null;
}

function applyPayload(data: any): void {
  if (!data || typeof data !== 'object') return;
  if (data.status) state.status = data.status;
  if (typeof data.project === 'string') state.project = data.project;
  if (typeof data.symbol_query === 'string' && data.symbol_query) state.symbolQuery = data.symbol_query;
  if (typeof data.query === 'string' && data.query) {
    state.ragQuery = data.query;
    state.memQuery = data.query;
  }
  if (data.subgraph) {
    state.subgraph = data.subgraph;
    state.selectedNode = data.subgraph.target || data.subgraph.nodes?.[0] || null;
  }
  if (Array.isArray(data.episodes)) state.episodes = data.episodes;
  if (Array.isArray(data.lab_runs)) state.labRuns = data.lab_runs;
  const reqTab = data.tab as TabKey;
  if (reqTab === 'overview' || reqTab === 'graph' || reqTab === 'rag_memory' || reqTab === 'lab') {
    state.tab = reqTab;
  }
}

function applyThemeContext(ctx?: McpUiHostContext): void {
  if (!ctx) return;
  if (ctx.theme) applyDocumentTheme(ctx.theme);
  if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
}

async function openFileInPane(absPath: string): Promise<void> {
  if (!absPath) return;
  const uri = toFileUri(absPath);
  try {
    const res = await app.request(
      {
        method: 'com.google.antigravity/toggle-aux-pane',
        params: { tabType: 'fileView', uri },
      },
      PASS_SCHEMA,
    );
    state.toast = res?.isError ? `Could not open ${absPath}` : `Opened ${absPath}`;
  } catch {
    state.toast = `Side pane preview unavailable on this surface (${absPath})`;
  }
  render();
}

async function attachToPrompt(text: string): Promise<void> {
  const caps = app.getHostCapabilities();
  if (!caps?.updateModelContext) {
    state.toast = 'Model context attachment not available on this surface.';
    render();
    return;
  }
  await app.updateModelContext({
    content: [{ type: 'text', text }],
  });
  state.toast = 'Attached context pill for next prompt.';
  render();
}

async function refreshAll(): Promise<void> {
  state.busy = true;
  render();
  try {
    const res = await app.callServerTool({
      name: 'local_ai_dashboard',
      arguments: {
        tab: state.tab,
        project: state.project || undefined,
        symbol_query: state.symbolQuery || undefined,
      },
    });
    applyPayload(parseToolPayload(res));
    state.toast = 'Telemetry refreshed.';
  } catch (err: any) {
    state.toast = `Refresh error: ${err?.message || err}`;
  } finally {
    state.busy = false;
    render();
  }
}

async function unloadOllama(): Promise<void> {
  state.busy = true;
  render();
  try {
    const res = await app.callServerTool({ name: 'local_llm_unload', arguments: {} });
    const data = parseToolPayload(res);
    state.toast = data?.unloaded?.length
      ? `Unloaded: ${data.unloaded.join(', ')}`
      : data?.note || 'No Ollama models loaded.';
    await refreshAll();
  } catch (err: any) {
    state.toast = `Unload error: ${err?.message || err}`;
    state.busy = false;
    render();
  }
}

async function fetchSubgraph(): Promise<void> {
  state.busy = true;
  render();
  try {
    const res = await app.callServerTool({
      name: 'app_get_graph_neighborhood',
      arguments: {
        project: state.project,
        symbol_query: state.symbolQuery,
        direction: state.direction,
        max_depth: state.depth,
        max_nodes: 36,
      },
    });
    const data = parseToolPayload(res);
    if (data) {
      state.subgraph = data;
      state.selectedNode = data.target || data.nodes?.[0] || null;
      state.toast = `Graph loaded: ${data.nodes?.length || 0} symbols, ${data.edges?.length || 0} edges.`;
    }
  } catch (err: any) {
    state.toast = `Graph error: ${err?.message || err}`;
  } finally {
    state.busy = false;
    render();
  }
}

async function runRagSearch(): Promise<void> {
  if (!state.ragQuery.trim()) return;
  state.busy = true;
  render();
  try {
    const res = await app.callServerTool({
      name: 'rag_search',
      arguments: {
        query: state.ragQuery.trim(),
        collection: state.ragCollection || undefined,
        mode: state.ragMode,
        top_k: 8,
      },
    });
    const data = parseToolPayload(res);
    state.ragResults = data?.hits || [];
    state.toast = `${state.ragResults.length} RAG hits (${data?.mode || state.ragMode}) in ${data?.elapsed_ms ?? 0} ms`;
  } catch (err: any) {
    state.toast = `RAG error: ${err?.message || err}`;
  } finally {
    state.busy = false;
    render();
  }
}

async function runMemorySearch(): Promise<void> {
  state.busy = true;
  render();
  try {
    const res = state.memQuery.trim()
      ? await app.callServerTool({
          name: 'memory_recall',
          arguments: { query: state.memQuery.trim(), top_k: 12 },
        })
      : await app.callServerTool({
          name: 'memory_manage',
          arguments: { action: 'list', limit: 20 },
        });
    const data = parseToolPayload(res);
    state.episodes = data?.episodes || [];
    state.toast = `Loaded ${state.episodes.length} memory episode(s).`;
  } catch (err: any) {
    state.toast = `Memory error: ${err?.message || err}`;
  } finally {
    state.busy = false;
    render();
  }
}

async function voteEpisode(id: number, helpful: boolean): Promise<void> {
  try {
    const res = await app.callServerTool({
      name: 'memory_feedback',
      arguments: { episode_id: id, helpful },
    });
    const data = parseToolPayload(res);
    state.toast = data?.ok
      ? `Episode #${id} Q: ${data.q_old} -> ${data.q_new}`
      : `Feedback failed: ${data?.error || 'unknown'}`;
    await runMemorySearch();
  } catch (err: any) {
    state.toast = `Feedback error: ${err?.message || err}`;
    render();
  }
}

async function deleteEpisode(id: number): Promise<void> {
  try {
    await app.callServerTool({
      name: 'memory_manage',
      arguments: { action: 'delete', episode_id: id },
    });
    state.toast = `Deleted episode #${id}.`;
    await runMemorySearch();
  } catch (err: any) {
    state.toast = `Delete error: ${err?.message || err}`;
    render();
  }
}

async function pruneMemory(): Promise<void> {
  try {
    const res = await app.callServerTool({
      name: 'memory_manage',
      arguments: { action: 'prune', max_q: -0.3, min_failures: 2 },
    });
    const data = parseToolPayload(res);
    state.toast = `Pruned ${data?.pruned_count ?? 0} stale episode(s).`;
    await runMemorySearch();
  } catch (err: any) {
    state.toast = `Prune error: ${err?.message || err}`;
    render();
  }
}

async function refreshLabRuns(): Promise<void> {
  state.busy = true;
  render();
  try {
    const res = await app.callServerTool({ name: 'app_get_lab_runs', arguments: { limit: 20 } });
    const data = parseToolPayload(res);
    state.labRuns = data?.runs || [];
    state.toast = `Loaded ${state.labRuns.length} lab run(s).`;
  } catch (err: any) {
    state.toast = `Lab error: ${err?.message || err}`;
  } finally {
    state.busy = false;
    render();
  }
}

function renderOverview(): string {
  const st = state.status || {};
  const gpu: GpuInfo = st.gpu || {};
  const lms = st.lmstudio || {};
  const oll = st.ollama || {};
  const cpp = st.two_stage_sandbox || {};
  const cuda = st.cuda_sandbox || {};
  const totalMb = Math.max(1, Number(gpu.total_mb || 6141));
  const usedMb = Number(gpu.used_mb || 0);
  const vramPct = Math.min(100, Math.round((usedMb / totalMb) * 100));
  const ragCols: any[] = st.rag_collections || [];
  const cgProjs: any[] = st.code_graph_projects || [];

  return `
    <div class="grid">
      <div class="card">
        <h2>NVIDIA GPU Telemetry
          <span class="pill ${gpu.available ? 'ok' : 'err'}">${gpu.available ? esc(gpu.sm_arch || 'Online') : 'Offline'}</span>
        </h2>
        <div>${esc(gpu.name || 'No NVIDIA GPU detected')}</div>
        <div class="meter"><div style="width:${vramPct}%"></div></div>
        <div class="row muted">
          <span>VRAM: ${usedMb} / ${totalMb} MB (${vramPct}%)</span>
          ${gpu.temperature_c != null ? `<span>Temp: ${gpu.temperature_c}°C</span>` : ''}
          ${gpu.utilization_pct != null ? `<span>Util: ${gpu.utilization_pct}%</span>` : ''}
        </div>
      </div>

      <div class="card">
        <h2>Local LLM & Embeddings
          <span class="pill ${lms.running ? 'ok' : 'warn'}">LMS: ${lms.running ? 'Up' : 'Down'}</span>
        </h2>
        <div class="muted">LM Studio models: ${(lms.models || []).length ? esc(lms.models.join(', ')) : 'None'}</div>
        <div class="row">
          <span class="pill ${oll.running ? 'ok' : 'warn'}">Ollama: ${oll.running ? `${(oll.loaded_models || []).length} loaded` : 'Idle'}</span>
          <button class="btn danger" id="btn-unload-ollama" ${state.busy ? 'disabled' : ''}>Unload Ollama VRAM</button>
        </div>
      </div>

      <div class="card">
        <h2>Native Hardware Sandboxes
          <span class="pill ${cuda.available ? 'ok' : 'warn'}">CUDA ${esc(cuda.sm_arch || 'n/a')}</span>
        </h2>
        <div class="muted">WSL C/C++: ${cpp.available ? esc(cpp.toolchain || 'GCC') : 'Unavailable'} (ASan: ${cpp.asan_supported ? 'Yes' : 'No'})</div>
        <div class="muted">NVCC: ${cuda.available ? esc(cuda.nvcc_version || 'Ready') : 'Unavailable'}</div>
      </div>

      <div class="card">
        <h2>Local Knowledge Stores</h2>
        <div class="muted">RAG Collections (${ragCols.length}): ${ragCols.map((c) => `${esc(c.name)} (${c.chunk_count})`).join(', ') || 'None'}</div>
        <div class="muted">Code Graphs (${cgProjs.length}): ${cgProjs.map((p) => `${esc(p.name)} (${p.symbols_count} syms)`).join(', ') || 'None'}</div>
        <div class="muted">Q-Memory Episodes: ${st.memory_stats?.total_episodes ?? state.episodes.length} (avg Q: ${st.memory_stats?.avg_q_value ?? 0})</div>
      </div>
    </div>
  `;
}

function renderGraph(): string {
  const projs: any[] = state.status?.code_graph_projects || [];
  const sub = state.subgraph;
  const nodes: any[] = sub?.nodes || [];
  const edges: any[] = sub?.edges || [];

  const W = 720;
  const H = 320;
  const cx = W / 2;
  const cy = H / 2;
  const pos = new Map<number, { x: number; y: number }>();

  if (nodes.length > 0) {
    const byDepth = new Map<number, any[]>();
    for (const n of nodes) {
      const d = Number(n.depth ?? 1);
      if (!byDepth.has(d)) byDepth.set(d, []);
      byDepth.get(d)!.push(n);
    }
    const sortedDepths = Array.from(byDepth.keys()).sort((a, b) => a - b);
    sortedDepths.forEach((d, ringIdx) => {
      const ring = byDepth.get(d)!;
      if (ring.length === 1 && ringIdx === 0) {
        pos.set(ring[0].id, { x: cx, y: cy });
      } else {
        const radius = ringIdx === 0 ? 55 : Math.min(135, 55 + ringIdx * 48);
        ring.forEach((n, idx) => {
          const angle = (2 * Math.PI * idx) / ring.length - Math.PI / 2;
          pos.set(n.id, {
            x: Math.round(cx + radius * 1.65 * Math.cos(angle)),
            y: Math.round(cy + radius * 0.92 * Math.sin(angle)),
          });
        });
      }
    });
  }

  const edgeSvg = edges
    .map((e) => {
      const a = pos.get(e.source);
      const b = pos.get(e.target);
      if (!a || !b) return '';
      const dash = e.type === 'inherits' ? '4 3' : '';
      return `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="rgba(139,148,158,0.45)" stroke-width="1.3" ${dash ? `stroke-dasharray="${dash}"` : ''} />`;
    })
    .join('');

  const nodeSvg = nodes
    .map((n) => {
      const p = pos.get(n.id);
      if (!p) return '';
      const isSel = state.selectedNode?.id === n.id;
      const isRoot = sub?.target?.id === n.id;
      const fill = isSel ? '#f0883e' : isRoot ? '#58a6ff' : n.kind === 'class' ? '#a371f7' : '#3fb950';
      return `
        <g class="node-circle" data-node-id="${n.id}">
          <circle cx="${p.x}" cy="${p.y}" r="${isRoot ? 11 : 8}" fill="${fill}" stroke="#0d1117" stroke-width="2" />
          <text x="${p.x}" y="${p.y + 18}" text-anchor="middle" font-size="10" fill="currentColor">${esc(n.name)}</text>
        </g>
      `;
    })
    .join('');

  const sel = state.selectedNode;
  const canAttach = Boolean(app.getHostCapabilities()?.updateModelContext);

  return `
    <div class="card">
      <h2>AST & Tree-sitter Call Graph Explorer</h2>
      <div class="row">
        <select id="graph-proj">
          ${projs.map((p) => `<option value="${esc(p.name)}" ${p.name === state.project ? 'selected' : ''}>${esc(p.name)} (${p.symbols_count})</option>`).join('')}
        </select>
        <input id="graph-sym" type="text" placeholder="Symbol name or semantic query (blank = hubs)" value="${esc(state.symbolQuery)}" />
        <select id="graph-dir">
          <option value="both" ${state.direction === 'both' ? 'selected' : ''}>both</option>
          <option value="callers" ${state.direction === 'callers' ? 'selected' : ''}>callers</option>
          <option value="callees" ${state.direction === 'callees' ? 'selected' : ''}>callees</option>
        </select>
        <button class="btn primary" id="btn-graph-go" ${state.busy ? 'disabled' : ''}>Inspect</button>
      </div>
      <div class="graph-wrap">
        ${
          nodes.length
            ? `<svg class="graph-svg" viewBox="0 0 ${W} ${H}">${edgeSvg}${nodeSvg}</svg>`
            : `<div class="muted" style="padding:18px">No graph nodes loaded yet. Pick a project and click Inspect.</div>`
        }
      </div>
      ${
        sel
          ? `<div class="item">
              <div class="row" style="justify-content:space-between">
                <strong>${esc(sel.qualname)}</strong>
                <span class="pill">${esc(sel.kind)}</span>
              </div>
              <div class="mono muted">${esc(sel.signature || '')}</div>
              <div class="muted">${esc(sel.rel_path)}:${sel.start_line} (in=${sel.in_degree ?? 0}, out=${sel.out_degree ?? 0})</div>
              <div class="row">
                <button class="btn" id="btn-open-node-file">Open File in Side Pane</button>
                ${canAttach ? '<button class="btn primary" id="btn-attach-node">Attach to Prompt</button>' : ''}
              </div>
            </div>`
          : ''
      }
    </div>
  `;
}

function renderRagMemory(): string {
  const cols: any[] = state.status?.rag_collections || [];
  const canAttach = Boolean(app.getHostCapabilities()?.updateModelContext);
  return `
    <div class="grid">
      <div class="card">
        <h2>Hybrid RAG (FTS5 BM25 + Vectors)</h2>
        <div class="row">
          <input id="rag-query" type="text" placeholder="Search symbol, error code, or concept..." value="${esc(state.ragQuery)}" />
          <select id="rag-col">
            <option value="">All collections</option>
            ${cols.map((c) => `<option value="${esc(c.name)}" ${c.name === state.ragCollection ? 'selected' : ''}>${esc(c.name)}</option>`).join('')}
          </select>
          <select id="rag-mode">
            <option value="hybrid" ${state.ragMode === 'hybrid' ? 'selected' : ''}>hybrid</option>
            <option value="bm25" ${state.ragMode === 'bm25' ? 'selected' : ''}>bm25</option>
            <option value="dense" ${state.ragMode === 'dense' ? 'selected' : ''}>dense</option>
          </select>
          <button class="btn primary" id="btn-rag-go" ${state.busy ? 'disabled' : ''}>Search</button>
        </div>
        <div class="item-list">
          ${
            state.ragResults.length
              ? state.ragResults
                  .map(
                    (h, i) => `
                  <div class="item">
                    <div class="row" style="justify-content:space-between">
                      <span class="mono">${esc(h.rel_path)}:${h.start_line}-${h.end_line}</span>
                      <span class="pill ok">${esc(h.retrieval_mode || state.ragMode)} · ${h.score}</span>
                    </div>
                    <pre class="snippet">${esc(h.snippet || '')}</pre>
                    <div class="row">
                      <button class="btn btn-open-rag" data-idx="${i}">Open File</button>
                      ${canAttach ? `<button class="btn btn-attach-rag" data-idx="${i}">Attach</button>` : ''}
                    </div>
                  </div>
                `,
                  )
                  .join('')
              : `<div class="muted">Run a query above to inspect RRF / BM25 / dense rankings.</div>`
          }
        </div>
      </div>

      <div class="card">
        <h2>Episodic Q-Memory
          <button class="btn danger" id="btn-prune-mem">Prune Negative</button>
        </h2>
        <div class="row">
          <input id="mem-query" type="text" placeholder="Filter episodes (blank = list top Q)" value="${esc(state.memQuery)}" />
          <button class="btn primary" id="btn-mem-go" ${state.busy ? 'disabled' : ''}>Query</button>
        </div>
        <div class="item-list">
          ${
            state.episodes.length
              ? state.episodes
                  .map(
                    (ep) => `
                  <div class="item">
                    <div class="row" style="justify-content:space-between">
                      <strong>#${ep.id} ${esc(ep.title)}</strong>
                      <span class="pill ${Number(ep.q_value) >= 0.4 ? 'ok' : Number(ep.q_value) < 0 ? 'err' : 'warn'}">Q=${ep.q_value}</span>
                    </div>
                    <div class="muted">${esc(ep.kind)} · ${esc(ep.project || 'global')} · +${ep.successes}/-${ep.failures}</div>
                    ${ep.solution ? `<div class="mono">${esc(ep.solution)}</div>` : ''}
                    <div class="row">
                      <button class="btn btn-ep-up" data-id="${ep.id}">Helpful (+Q)</button>
                      <button class="btn btn-ep-down" data-id="${ep.id}">Unhelpful (-Q)</button>
                      <button class="btn danger btn-ep-del" data-id="${ep.id}">Delete</button>
                    </div>
                  </div>
                `,
                  )
                  .join('')
              : `<div class="muted">No matching episodes stored.</div>`
          }
        </div>
      </div>
    </div>
  `;
}

function renderLab(): string {
  const runs = state.labRuns || [];
  const autotuneRun = runs.find((r) => Array.isArray(r.summary?.trials) && r.summary.trials.length > 0);
  let chartSvg = '';
  if (autotuneRun) {
    const trials: any[] = autotuneRun.summary.trials.filter((t: any) => t.median_us != null);
    if (trials.length > 0) {
      const maxUs = Math.max(...trials.map((t) => Number(t.median_us)));
      const W = 680;
      const barW = Math.max(24, Math.min(72, Math.floor((W - 40) / trials.length) - 10));
      const bars = trials
        .map((t, i) => {
          const val = Number(t.median_us);
          const h = Math.max(8, Math.round((val / Math.max(1e-6, maxUs)) * 85));
          const x = 20 + i * (barW + 10);
          const y = 100 - h;
          return `
            <rect x="${x}" y="${y}" width="${barW}" height="${h}" rx="4" fill="#58a6ff" />
            <text x="${x + barW / 2}" y="${y - 4}" text-anchor="middle" font-size="10" fill="currentColor">${val.toFixed(1)}us</text>
            <text x="${x + barW / 2}" y="116" text-anchor="middle" font-size="10" fill="currentColor">#${t.trial}</text>
          `;
        })
        .join('');
      chartSvg = `
        <div class="card">
          <h2>Latest Autotuner Timings (${esc(autotuneRun.tool)} · speedup ${autotuneRun.summary.speedup ?? 1}x)</h2>
          <svg viewBox="0 0 ${W} 125" style="width:100%;height:125px;display:block">${bars}</svg>
        </div>
      `;
    }
  }

  return `
    ${chartSvg}
    <div class="card">
      <h2>Hardware Verification & Autotuner Runs
        <button class="btn" id="btn-lab-refresh" ${state.busy ? 'disabled' : ''}>Reload Runs</button>
      </h2>
      <div class="item-list">
        ${
          runs.length
            ? runs
                .map((r) => {
                  const s = r.summary || {};
                  const badges = [
                    s.sm_arch ? `${s.sm_arch}` : '',
                    s.median_us != null ? `${s.median_us} us` : s.best_median_us != null ? `best ${s.best_median_us} us` : '',
                    s.speedup != null ? `${s.speedup}x` : '',
                    s.max_registers != null ? `${s.max_registers} regs` : s.best_registers != null ? `${s.best_registers} regs` : '',
                    s.min_occupancy_pct != null ? `${s.min_occupancy_pct}% occ` : s.best_occupancy_pct != null ? `${s.best_occupancy_pct}% occ` : '',
                    s.packed_simd_insns != null ? `${s.packed_simd_insns} SIMD` : '',
                  ].filter(Boolean);
                  return `
                    <div class="item">
                      <div class="row" style="justify-content:space-between">
                        <strong>${esc(r.tool)} <span class="muted">(${esc(r.lang)})</span></strong>
                        <span class="pill ${r.ok ? 'ok' : 'err'}">${r.ok ? 'PASS' : 'FAIL'}</span>
                      </div>
                      <div class="mono muted">${badges.map((b) => esc(b)).join(' · ') || esc(JSON.stringify(s))}</div>
                    </div>
                  `;
                })
                .join('')
            : `<div class="muted">No C++/CUDA/GPU hardware runs recorded in brain.sqlite yet.</div>`
        }
      </div>
    </div>
  `;
}

function render(): void {
  const root = document.getElementById('app-root');
  if (!root) return;

  const bodyHtml =
    state.tab === 'overview'
      ? renderOverview()
      : state.tab === 'graph'
        ? renderGraph()
        : state.tab === 'rag_memory'
          ? renderRagMemory()
          : renderLab();

  root.innerHTML = `
    <div class="shell">
      <div class="topbar">
        <div class="brand">
          <h1>Local AI Lab</h1>
          <span class="pill ${state.busy ? 'warn' : 'ok'}">${state.busy ? 'Working...' : 'Ready'}</span>
        </div>
        <div class="tabs">
          <button class="tab-btn ${state.tab === 'overview' ? 'active' : ''}" data-tab="overview">Overview</button>
          <button class="tab-btn ${state.tab === 'graph' ? 'active' : ''}" data-tab="graph">AST Graph</button>
          <button class="tab-btn ${state.tab === 'rag_memory' ? 'active' : ''}" data-tab="rag_memory">RAG & Memory</button>
          <button class="tab-btn ${state.tab === 'lab' ? 'active' : ''}" data-tab="lab">C++ / CUDA Lab</button>
          <button class="btn" id="btn-refresh" ${state.busy ? 'disabled' : ''}>Refresh</button>
        </div>
      </div>
      ${state.toast ? `<div class="toast">${esc(state.toast)}</div>` : ''}
      ${bodyHtml}
    </div>
  `;

  root.querySelectorAll<HTMLButtonElement>('.tab-btn').forEach((btn) => {
    btn.onclick = () => {
      state.tab = btn.dataset.tab as TabKey;
      render();
      if (state.tab === 'graph' && !(state.subgraph?.nodes?.length) && state.project) {
        void fetchSubgraph();
      } else if (state.tab === 'rag_memory' && state.episodes.length === 0) {
        void runMemorySearch();
      }
    };
  });
  const refreshBtn = document.getElementById('btn-refresh');
  if (refreshBtn) refreshBtn.onclick = () => void refreshAll();

  const unloadBtn = document.getElementById('btn-unload-ollama');
  if (unloadBtn) unloadBtn.onclick = () => void unloadOllama();

  const graphProj = document.getElementById('graph-proj') as HTMLSelectElement | null;
  const graphSym = document.getElementById('graph-sym') as HTMLInputElement | null;
  const graphDir = document.getElementById('graph-dir') as HTMLSelectElement | null;
  const graphGo = document.getElementById('btn-graph-go');
  if (graphProj) graphProj.onchange = () => { state.project = graphProj.value; };
  if (graphSym) graphSym.oninput = () => { state.symbolQuery = graphSym.value; };
  if (graphDir) graphDir.onchange = () => { state.direction = graphDir.value; };
  if (graphGo) graphGo.onclick = () => void fetchSubgraph();

  root.querySelectorAll<SVGGElement>('.node-circle').forEach((g) => {
    g.onclick = () => {
      const id = Number(g.dataset.nodeId);
      const found = (state.subgraph?.nodes || []).find((n: any) => n.id === id);
      if (found) {
        state.selectedNode = found;
        render();
      }
    };
  });

  const openNodeBtn = document.getElementById('btn-open-node-file');
  if (openNodeBtn && state.selectedNode?.abs_path) {
    openNodeBtn.onclick = () => void openFileInPane(state.selectedNode.abs_path);
  }
  const attachNodeBtn = document.getElementById('btn-attach-node');
  if (attachNodeBtn && state.selectedNode) {
    attachNodeBtn.onclick = () =>
      void attachToPrompt(
        `Symbol: ${state.selectedNode.qualname} (${state.selectedNode.rel_path}:${state.selectedNode.start_line})\nSignature: ${state.selectedNode.signature}`,
      );
  }

  const ragInput = document.getElementById('rag-query') as HTMLInputElement | null;
  const ragCol = document.getElementById('rag-col') as HTMLSelectElement | null;
  const ragMode = document.getElementById('rag-mode') as HTMLSelectElement | null;
  const ragGo = document.getElementById('btn-rag-go');
  if (ragInput) ragInput.oninput = () => { state.ragQuery = ragInput.value; };
  if (ragCol) ragCol.onchange = () => { state.ragCollection = ragCol.value; };
  if (ragMode) ragMode.onchange = () => { state.ragMode = ragMode.value; };
  if (ragGo) ragGo.onclick = () => void runRagSearch();

  root.querySelectorAll<HTMLButtonElement>('.btn-open-rag').forEach((btn) => {
    btn.onclick = () => {
      const hit = state.ragResults[Number(btn.dataset.idx)];
      if (hit?.abs_path) void openFileInPane(hit.abs_path);
    };
  });
  root.querySelectorAll<HTMLButtonElement>('.btn-attach-rag').forEach((btn) => {
    btn.onclick = () => {
      const hit = state.ragResults[Number(btn.dataset.idx)];
      if (hit) {
        void attachToPrompt(`${hit.rel_path}:${hit.start_line}-${hit.end_line}\n${hit.snippet}`);
      }
    };
  });

  const memInput = document.getElementById('mem-query') as HTMLInputElement | null;
  const memGo = document.getElementById('btn-mem-go');
  const pruneBtn = document.getElementById('btn-prune-mem');
  if (memInput) memInput.oninput = () => { state.memQuery = memInput.value; };
  if (memGo) memGo.onclick = () => void runMemorySearch();
  if (pruneBtn) pruneBtn.onclick = () => void pruneMemory();

  root.querySelectorAll<HTMLButtonElement>('.btn-ep-up').forEach((btn) => {
    btn.onclick = () => void voteEpisode(Number(btn.dataset.id), true);
  });
  root.querySelectorAll<HTMLButtonElement>('.btn-ep-down').forEach((btn) => {
    btn.onclick = () => void voteEpisode(Number(btn.dataset.id), false);
  });
  root.querySelectorAll<HTMLButtonElement>('.btn-ep-del').forEach((btn) => {
    btn.onclick = () => void deleteEpisode(Number(btn.dataset.id));
  });

  const labRef = document.getElementById('btn-lab-refresh');
  if (labRef) labRef.onclick = () => void refreshLabRuns();
}

app.ontoolinput = ({ arguments: args }) => {
  if (args && typeof args === 'object' && typeof args.tab === 'string') {
    const t = args.tab as TabKey;
    if (t === 'overview' || t === 'graph' || t === 'rag_memory' || t === 'lab') {
      state.tab = t;
    }
  }
  state.busy = true;
  render();
};

app.ontoolresult = (result) => {
  state.busy = false;
  applyPayload(parseToolPayload(result));
  render();
};

app.onhostcontextchanged = (ctx) => {
  applyThemeContext(ctx);
};

render();
void (async () => {
  try {
    await app.connect();
    applyThemeContext(app.getHostContext());
  } catch (err: any) {
    state.toast = `Host connect error: ${err?.message || err}`;
  }
  render();
})();
