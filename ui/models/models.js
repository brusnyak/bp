/* Model & Gateway router UI. Talks to /api/* on the FastAPI backend; with ?mock=1 it
   reads ui/models/mock/*.json so the page can be previewed without the server.
   Every network call fails soft: the page still renders, errors show inline. */
document.addEventListener('DOMContentLoaded', () => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const t = (s) => (window.i18n ? window.i18n.t(s) : s);
  const MOCK = /[?&]mock=1\b/.test(location.search);

  const state = {
    hardware: null,
    models: [],
    languages: [],
    providers: [],
    presets: [],
    src: 'en',
    tgt: 'sk',
    plan: null,
    route: null,
    tab: 'stt',
    search: '',
    landLang: '',
    profile: 'this',
    profiles: [],
    job: null,
    mode: 'live',
    goal: 'near_realtime',
    voiceClone: false,
    activeProviderId: 'local_modular',
    fallbackToLocal: true,
  };

  /* ---------- guest token ---------- */
  async function ensureToken() {
    const existing = localStorage.getItem('bp_token') || localStorage.getItem('userToken');
    if (existing) {
      try {
        localStorage.setItem('bp_token', existing);
        localStorage.setItem('userToken', existing);
      } catch (_) {}
      return;
    }
    try {
      const r = await fetch('/api/guest', { method: 'POST' });
      if (r.ok) {
        const d = await r.json();
        localStorage.setItem('bp_token', d.token);
        localStorage.setItem('userToken', d.token);
      }
    } catch (_) { /* backend may be down; mock mode handles it */ }
  }

  /* ---------- mock & API fetch ---------- */
  async function mock(path) {
    const r = await fetch(`/ui/models/mock/${path}.json`, { cache: 'no-cache' });
    if (!r.ok) throw new Error(`mock ${path}: ${r.status}`);
    return r.json();
  }

  // Models is often the first page opened, so it must be able to start its own guest session.
  let renewing = null; // one renewal shared by all requests that failed together
  function guestToken() {
    renewing = renewing || requestGuestToken().finally(() => { renewing = null; });
    return renewing;
  }

  async function requestGuestToken() {
    localStorage.removeItem('bp_token');
    localStorage.removeItem('userToken');
    const r = await fetch('/api/guest', { method: 'POST' });
    if (!r.ok) return null;
    const { token } = await r.json();
    localStorage.setItem('userToken', token);
    localStorage.setItem('bp_token', token);
    return token;
  }

  async function api(path, opts = {}, retried = false) {
    if (MOCK) {
      const map = {
        '/hardware': 'hardware',
        '/catalog': 'catalog',
        '/route/plan': 'plan',
        '/route': 'route',
      };
      const base = path.split('?')[0];
      const key = map[base];
      if (key) return mock(key);
      if (base.startsWith('/jobs/')) return mock('jobs');
      if (base === '/config') return { config: { mode: state.mode, goal: state.goal, provider: { active_provider: state.activeProviderId, fallback_to_local: state.fallbackToLocal } }, providers: [], presets: [] };
      if (base === '/providers') return { providers: [{ id: 'local_modular', label: 'Local Modular (Open Weights)', kind: 'local', stages: ['stt', 'mt', 'tts'], default_model: 'faster-whisper + opus-mt + piper', configured: true, ready_reason: 'Ready locally', builtin: true }] };
      throw new Error(`no mock for ${path}`);
    }
    const token = localStorage.getItem('bp_token') || localStorage.getItem('userToken');
    const headers = { ...(opts.headers || {}) };
    if (token) headers.Authorization = `Bearer ${token}`;
    const r = await fetch('/api' + path, { ...opts, headers });
    if (r.status === 401 && !retried) {
      // Another request may already have renewed the token while this one was in flight.
      const current = localStorage.getItem('bp_token') || localStorage.getItem('userToken');
      if ((current && current !== token) || await guestToken()) return api(path, opts, true);
    }
    const data = await r.json();
    if (!r.ok) {
      const detail = (data.errors && data.errors.map((e) => `${e.path}: ${e.message}`).join('; ')) || data.detail || r.status;
      throw new Error(String(detail));
    }
    return data;
  }

  /* ---------- toast ---------- */
  const toast = $('#toast');
  let toastTimer = null;
  function showToast(msg, kind = 'info') {
    if (!toast) return;
    toast.textContent = msg;
    toast.className = 'toast show ' + kind;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toast.className = 'toast hidden'; }, 2800);
  }

  /* ---------- hardware ---------- */
  function renderHardware() {
    renderProfileTabs();
    const prof = state.profiles.find((x) => x.key === state.profile);
    const h = state.profile === 'this' || !prof ? (state.hardware || {}) : { cpu_cores: prof.cpu_cores, ram_gb: prof.ram_gb, gpu: prof.gpu, disk_free_gb: null };
    const list = $('#hwList');
    if (!list) return;
    list.textContent = '';
    const gpu = (h.gpu && h.gpu.backend && h.gpu.backend !== 'cpu') ? h.gpu : null;
    const rows = [
      { label: t('CPU'), value: h.cpu_cores != null ? h.cpu_cores + ' cores' : '—' },
      { label: t('RAM'), value: h.ram_gb != null ? h.ram_gb + ' GB' : '—' },
      { label: t('GPU'), value: gpu ? (gpu.name || gpu.backend) : '—' },
      { label: t('VRAM'), value: gpu && gpu.vram_gb != null ? gpu.vram_gb + ' GB' : '—' },
      { label: t('Free disk'), value: h.disk_free_gb != null ? h.disk_free_gb + ' GB' : '—' },
    ];
    rows.forEach((row) => {
      const item = document.createElement('div');
      item.className = 'tile';
      const label = document.createElement('span');
      label.className = 'tile-label';
      label.textContent = row.label;
      const value = document.createElement('span');
      value.className = 'tile-value';
      value.textContent = row.value;
      item.appendChild(label);
      item.appendChild(value);
      list.appendChild(item);
    });
    const v = $('#hwVerdict');
    if (v) {
      if (gpu && gpu.vram_gb != null && gpu.vram_gb >= 4) {
        v.textContent = state.profile === 'this' ? t('This machine has a GPU: the recommended route can use larger models.') : t('Planning for this target: fit labels below are for it, not for this computer.');
      } else if (gpu && gpu.backend === 'mps') {
        v.textContent = t('Apple Silicon: small and medium models run on the GPU or CPU; CUDA-only models are marked too heavy.');
      } else {
        v.textContent = state.profile === 'this' ? t('This machine has no GPU: the recommended route uses small CPU models.') : t('Planning for a CPU-only target: GPU-only models are marked too heavy.');
      }
    }
  }

  function renderProfileTabs() {
    const box = $('#profileTabs');
    if (!box) return;
    box.textContent = '';
    const mk = (key, label) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.dataset.profile = key;
      b.setAttribute('aria-pressed', String(state.profile === key));
      b.textContent = label;
      box.appendChild(b);
    };
    mk('this', t('This computer'));
    state.profiles.forEach((p) => mk(p.key, p.label));
  }

  /* ---------- language picker ---------- */
  function renderLanguages() {
    const srcSel = $('#srcLang'), tgtSel = $('#tgtLang'), landLang = $('#landLang');
    if (!srcSel || !tgtSel || !landLang) return;
    [srcSel, tgtSel].forEach((s) => { s.textContent = ''; });
    landLang.textContent = '';
    {
      const all = document.createElement('option');
      all.value = '';
      all.textContent = t('All languages');
      landLang.appendChild(all);
    }
    const seen = new Set();
    state.languages.forEach((l) => {
      if (seen.has(l.code)) return;
      seen.add(l.code);
      const opt = document.createElement('option');
      opt.value = l.code;
      opt.textContent = (l.name || l.code.toUpperCase()) + ' (' + l.code + ')';
      srcSel.appendChild(opt);
      tgtSel.appendChild(opt.cloneNode(true));
      landLang.appendChild(opt.cloneNode(true));
    });
    if ([...srcSel.options].some((o) => o.value === state.src)) srcSel.value = state.src;
    if ([...tgtSel.options].some((o) => o.value === state.tgt)) tgtSel.value = state.tgt;
  }

  /* ---------- gateway mode, goal, presets & providers ---------- */
  function applyGatewaySnapshot(snap) {
    if (!snap) return;
    if (Array.isArray(snap.providers)) state.providers = snap.providers;
    if (Array.isArray(snap.presets)) state.presets = snap.presets;
    const cfg = snap.config || {};
    if (cfg.mode) state.mode = cfg.mode;
    if (cfg.goal) state.goal = cfg.goal;
    if (typeof cfg.voice_clone === 'boolean') state.voiceClone = cfg.voice_clone;
    const prv = cfg.provider || {};
    if (prv.active_provider) state.activeProviderId = prv.active_provider;
    if (typeof prv.fallback_to_local === 'boolean') state.fallbackToLocal = prv.fallback_to_local;
    const route = cfg.route || {};
    if (route.source_lang) state.src = route.source_lang;
    if (route.target_lang) state.tgt = route.target_lang;
  }

  function renderGatewayControls() {
    $$('#gwModes [data-mode]').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.mode === state.mode));
    });
    $$('#gwGoals [data-goal]').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.goal === state.goal));
    });
    const fb = $('#gwFallback');
    if (fb) fb.checked = Boolean(state.fallbackToLocal);

    const presetsBox = $('#gwPresets');
    if (presetsBox) {
      presetsBox.textContent = '';
      state.presets.forEach((pr) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'btn';
        b.textContent = pr.label;
        b.title = pr.description || pr.id;
        b.dataset.preset = pr.id;
        presetsBox.appendChild(b);
      });
    }
    renderProviders();
  }

  async function patchGatewayConfig(patch) {
    if (MOCK) {
      await loadPlan();
      return;
    }
    try {
      const snap = await api('/config', {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      });
      applyGatewaySnapshot(snap);
      renderGatewayControls();
      await loadPlan();
    } catch (e) {
      showToast('Config update failed: ' + e.message, 'error');
    }
  }

  function renderProviders() {
    const sel = $('#gwProvider');
    const box = $('#providerList');
    if (sel) {
      sel.textContent = '';
      const list = state.providers.length
        ? state.providers
        : [{ id: 'local_modular', label: 'Local Modular (Open Weights)' }];
      list.forEach((p) => {
        const opt = document.createElement('option');
        opt.value = p.id;
        opt.textContent = p.configured ? `${p.label} — ready` : `${p.label} (${p.env_var || 'setup'})`;
        sel.appendChild(opt);
      });
      if ([...sel.options].some((o) => o.value === state.activeProviderId)) {
        sel.value = state.activeProviderId;
      }
    }
    if (!box) return;
    box.textContent = '';
    state.providers.forEach((p) => {
      const card = document.createElement('div');
      card.className = 'provider-card' + (p.id === state.activeProviderId ? ' active' : '');

      const head = document.createElement('div');
      head.className = 'provider-card-head';
      const title = document.createElement('span');
      title.className = 'provider-card-title';
      title.textContent = p.label;
      head.appendChild(title);

      const chip = document.createElement('span');
      chip.className = 'chip ' + (p.configured ? 'ok' : 'warn');
      chip.textContent = p.configured ? t('Ready') : (p.env_var ? `Set ${p.env_var}` : t('Setup needed'));
      head.appendChild(chip);
      card.appendChild(head);

      const meta = document.createElement('div');
      meta.className = 'provider-card-meta';
      const line1 = document.createElement('span');
      line1.textContent = p.ready_reason || p.notes || '';
      meta.appendChild(line1);
      const line2 = document.createElement('span');
      line2.textContent = `Stages: ${(p.stages || []).join(', ')} · Default: ${p.default_model}`;
      meta.appendChild(line2);
      card.appendChild(meta);

      const actions = document.createElement('div');
      actions.className = 'provider-actions';

      const useBtn = document.createElement('button');
      useBtn.type = 'button';
      useBtn.className = p.id === state.activeProviderId ? 'btn btn-primary' : 'btn';
      useBtn.textContent = p.id === state.activeProviderId ? t('Active') : t('Use');
      useBtn.addEventListener('click', () => {
        state.activeProviderId = p.id;
        const providerPatch = { active_provider: p.id };
        const stages = p.stages || [];
        if (p.id === 'local_modular') {
          providerPatch.stt_provider = 'local_modular';
          providerPatch.mt_provider = 'local_modular';
          providerPatch.tts_provider = 'local_modular';
        } else {
          if (stages.includes('stt')) providerPatch.stt_provider = p.id;
          if (stages.includes('mt')) providerPatch.mt_provider = p.id;
          if (stages.includes('tts')) providerPatch.tts_provider = p.id;
        }
        patchGatewayConfig({
          goal: p.id === 'local_modular' ? state.goal : (p.clone ? 'voice_clone' : 'api_first'),
          provider: providerPatch,
        });
      });
      actions.appendChild(useBtn);

      if (p.kind !== 'local') {
        const testBtn = document.createElement('button');
        testBtn.type = 'button';
        testBtn.className = 'btn';
        testBtn.textContent = t('Test');
        testBtn.addEventListener('click', async () => {
          testBtn.disabled = true;
          try {
            const res = await api('/providers/' + encodeURIComponent(p.id) + '/test', { method: 'POST' });
            const ok = Boolean(res.reachable);
            chip.className = 'chip ' + (ok ? 'ok' : 'warn');
            chip.textContent = ok ? t('Reachable') : (res.probe_detail || res.ready_reason || t('Unavailable'));
            showToast(ok ? `${p.label} reachable` : `${p.label}: ${res.probe_detail || res.ready_reason}`, ok ? 'info' : 'error');
          } catch (err) {
            showToast('Test failed: ' + err.message, 'error');
          } finally {
            testBtn.disabled = false;
          }
        });
        actions.appendChild(testBtn);
      }

      if (!p.builtin) {
        const rm = document.createElement('button');
        rm.type = 'button';
        rm.className = 'btn';
        rm.textContent = t('Remove');
        rm.addEventListener('click', async () => {
          try {
            const res = await api('/providers/' + encodeURIComponent(p.id), { method: 'DELETE' });
            state.providers = res.providers || [];
            if (state.activeProviderId === p.id) state.activeProviderId = 'local_modular';
            renderProviders();
            renderEngineDatalists();
            loadPlan();
            showToast('Removed adapter ' + p.id, 'info');
          } catch (err) {
            showToast('Remove failed: ' + err.message, 'error');
          }
        });
        actions.appendChild(rm);
      }

      card.appendChild(actions);
      box.appendChild(card);
    });
  }

  /* ---------- plan ---------- */
  function renderPlan() {
    const empty = $('#planEmpty'), full = $('#planFull');
    if (!state.plan) {
      if (empty) empty.hidden = false;
      if (full) full.hidden = true;
      return;
    }
    if (empty) empty.hidden = true;
    if (full) full.hidden = false;
    const p = state.plan;
    const chain = $('#chain');
    chain.textContent = '';
    const stage = (model) => {
      const chip = document.createElement('span');
      chip.className = 'stage-chip' + (model && model.installed ? ' installed' : '');
      chip.textContent = model ? (model.name || model.id) : '—';
      return chip;
    };
    chain.appendChild(stage(p.stt));
    chain.appendChild(makeArrow());
    chain.appendChild(stage(p.mt));
    chain.appendChild(makeArrow());
    chain.appendChild(stage(p.tts));

    const sizeEl = $('#planSize');
    if (sizeEl) {
      if (p.total_mb != null && p.total_mb > 0) {
        sizeEl.textContent = `≈ ${p.total_mb.toFixed(0)} MB to download`;
      } else if ((p.missing || []).length === 0) {
        sizeEl.textContent = t('All stages ready for this route (0 MB to download).');
      } else {
        sizeEl.textContent = '';
      }
    }
    const noteEl = $('#planNote');
    if (noteEl) {
      const extras = [];
      if (p.strategy) extras.push(`strategy: ${p.strategy}`);
      if (p.mode) extras.push(`mode: ${p.mode}`);
      noteEl.textContent = [p.note, extras.length ? `(${extras.join(' · ')})` : ''].filter(Boolean).join(' ');
    }

    const btn = $('#planInstall');
    const missing = p.missing || [];
    const complete = !!(p.stt && p.mt && p.tts);
    btn.disabled = !complete;
    btn.textContent = missing.length
      ? `${t('Install')} ${missing.length} ${t('missing')} · ${t('use route')}`
      : t('Use this route');
    btn.title = complete ? '' : t('No complete route for this pair on this target.');
    btn.onclick = async () => {
      try {
        if (missing.length) {
          const j = await api('/models/install', {
            method: 'POST',
            body: JSON.stringify({ ids: missing }),
            headers: { 'Content-Type': 'application/json' },
          });
          state.job = j.job_id;
          state.pendingPlan = p;   // activate the route when the install finishes
          showToast('Install started', 'info');
          pollJob();
        } else {
          await activateRoute(p);
        }
      } catch (e) {
        showToast('Failed: ' + e.message, 'error');
      }
    };
  }

  function makeArrow() {
    const a = document.createElement('span');
    a.className = 'arrow';
    a.textContent = '→';
    return a;
  }

  /* ---------- model cards (rows) ---------- */
  function renderLandscape() {
    const list = $('#landList');
    if (!list) return;
    list.textContent = '';
    let models = state.models.filter((m) => m.stage === state.tab);
    if (state.landLang) models = models.filter((m) => (m.languages || []).includes(state.landLang));
    if (state.search) {
      const s = state.search.toLowerCase();
      models = models.filter((m) => (`${m.name} ${m.id} ${m.engine} ${(m.languages || []).join(' ')}`).toLowerCase().includes(s));
    }
    models.sort((a, b) => (b.recommended ? 1 : 0) - (a.recommended ? 1 : 0) || (a.size_mb || 0) - (b.size_mb || 0));
    if (models.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'empty';
      empty.textContent = t('No models match.');
      list.appendChild(empty);
      return;
    }
    models.forEach((m) => {
      const row = document.createElement('article');
      row.className = 'model-row';
      const head = document.createElement('div');
      head.className = 'model-head';
      const h4 = document.createElement('h4');
      h4.textContent = m.name || m.id;
      head.appendChild(h4);
      const engine = document.createElement('span');
      engine.className = 'engine';
      engine.textContent = m.engine;
      head.appendChild(engine);
      if (m.installed) {
        const chip = document.createElement('span');
        chip.className = 'chip ok';
        chip.textContent = t('Installed');
        head.appendChild(chip);
      }
      const fitText = { good: t('Runs well'), ok: t('Runs'), 'too-heavy': t('Too heavy') }[m.fit] || m.fit;
      const fitCls = { good: 'ok', ok: 'warn', 'too-heavy': 'bad' }[m.fit] || '';
      const basis = m.fit_basis === 'measured' ? t('measured') : (m.fit_basis === 'untested' ? t('not tested on this target') : t('from specs'));
      const fitBadge = document.createElement('span');
      fitBadge.className = 'chip ' + fitCls;
      fitBadge.textContent = `${fitText} · ${basis}`;
      head.appendChild(fitBadge);
      if (m.recommended) {
        const chip = document.createElement('span');
        chip.className = 'chip accent';
        chip.textContent = t('Recommended');
        head.appendChild(chip);
      }
      row.appendChild(head);

      const meta = document.createElement('div');
      meta.className = 'model-meta';
      if (m.size_mb != null) {
        const span = document.createElement('span');
        span.textContent = m.size_mb > 0 ? `${m.size_mb.toFixed(0)} MB` : t('API / remote');
        meta.appendChild(span);
      }
      const devs = document.createElement('span');
      devs.textContent = (m.devices || []).join(' · ');
      meta.appendChild(devs);
      if (m.streaming) {
        const span = document.createElement('span');
        span.textContent = 'streaming';
        meta.appendChild(span);
      }
      if (m.clone) {
        const span = document.createElement('span');
        span.textContent = 'cloning';
        meta.appendChild(span);
      }
      row.appendChild(meta);

      const actions = document.createElement('div');
      actions.className = 'model-actions';
      if (m.installed) {
        const b = document.createElement('button');
        b.className = 'btn btn-primary';
        b.dataset.act = 'use';
        b.dataset.id = m.id;
        b.textContent = t('Use');
        actions.appendChild(b);
      } else {
        const b = document.createElement('button');
        b.className = 'btn';
        b.dataset.act = 'install';
        b.dataset.id = m.id;
        b.textContent = t('Install');
        actions.appendChild(b);
      }
      const bRem = document.createElement('button');
      bRem.className = 'btn';
      bRem.dataset.act = 'remove';
      bRem.dataset.id = m.id;
      bRem.disabled = !m.installed || (m.source && m.source.kind === 'provider');
      bRem.textContent = t('Remove');
      actions.appendChild(bRem);
      row.appendChild(actions);

      if (m.licence) {
        const p = document.createElement('p');
        p.className = 'licence';
        p.textContent = t('Licence') + ': ';
        const a = document.createElement('a');
        a.href = m.licence.url || '#';
        a.target = '_blank';
        a.rel = 'noopener';
        a.textContent = m.licence.label;
        p.appendChild(a);
        row.appendChild(p);
      }
      if (m.when) {
        const p = document.createElement('p');
        p.className = 'model-when';
        p.textContent = m.when;
        row.appendChild(p);
      } else if (m.why) {
        const p = document.createElement('p');
        p.className = 'model-when';
        p.textContent = m.why;
        row.appendChild(p);
      }
      if (m.avoid_when) {
        const p = document.createElement('p');
        p.className = 'model-avoid';
        p.textContent = t('Avoid when') + ': ' + m.avoid_when;
        row.appendChild(p);
      }
      const measured = (m.measured || []).slice(0, 4);
      if (measured.length > 0) {
        const factsDiv = document.createElement('div');
        factsDiv.className = 'model-facts';
        measured.forEach((x) => {
          const chip = document.createElement('span');
          chip.className = 'chip';
          chip.title = x.source || '';
          chip.textContent = `${x.hardware || x.device || ''}: ${x.metric} ${x.value}`;
          factsDiv.appendChild(chip);
        });
        row.appendChild(factsDiv);
      }
      const pNote = document.createElement('p');
      pNote.className = 'model-note';
      pNote.textContent = m.notes || '';
      row.appendChild(pNote);
      list.appendChild(row);
    });
  }

  $('#landList').addEventListener('click', (e) => {
    const b = e.target.closest('[data-act]');
    if (!b) return;
    const id = b.dataset.id;
    const act = b.dataset.act;
    if (act === 'install') installModel([id]);
    else if (act === 'remove') removeModel(id);
    else if (act === 'use') useInstalledModel(id);
  });

  async function useInstalledModel(id) {
    const model = state.models.find((m) => m.id === id);
    if (!model) return;
    const patch = { engines: {}, provider: {} };
    const isProviderEntry = model.source && model.source.kind === 'provider';
    const providerId = (model.source && model.source.provider_id) || model.engine;

    if (model.stage === 'stt') {
      if (model.engine) patch.engines.stt_engine = model.engine;
      patch.engines.stt_model = model.id;
      patch.provider.stt_provider = isProviderEntry ? providerId : 'local_modular';
    } else if (model.stage === 'mt') {
      patch.engines.mt_engine = model.engine || model.id;
      patch.provider.mt_provider = isProviderEntry ? providerId : 'local_modular';
    } else if (model.stage === 'tts') {
      patch.engines.tts_engine = model.engine || model.id;
      patch.provider.tts_provider = isProviderEntry ? providerId : 'local_modular';
    } else if (model.stage === 'unified') {
      patch.engines.stt_engine = model.engine || model.id;
      patch.engines.stt_model = model.id;
      patch.engines.mt_engine = model.engine || model.id;
      patch.engines.tts_engine = model.engine || model.id;
    }

    if (isProviderEntry && state.providers.some((p) => p.id === providerId)) {
      patch.provider.active_provider = providerId;
    }
    if (Object.keys(patch.provider).length === 0) delete patch.provider;
    if (Object.keys(patch.engines).length === 0) delete patch.engines;

    await patchGatewayConfig(patch);
    showToast('Active route updated to ' + (model.name || model.id), 'info');
  }

  /* ---------- install / remove ---------- */
  async function installModel(ids) {
    try {
      const j = await api('/models/install', {
        method: 'POST',
        body: JSON.stringify({ ids }),
        headers: { 'Content-Type': 'application/json' },
      });
      state.job = j.job_id;
      showToast('Install queued', 'info');
      pollJob();
    } catch (e) {
      showToast('Install failed: ' + e.message, 'error');
    }
  }

  async function removeModel(id) {
    if (!confirm(t('Remove this model?'))) return;
    try {
      await api('/models/' + encodeURIComponent(id), { method: 'DELETE' });
      showToast('Removed', 'info');
      loadCatalog();
    } catch (e) {
      showToast('Remove failed: ' + e.message, 'error');
    }
  }

  /* ---------- job polling ---------- */
  async function activateRoute(p) {
    await api('/route', {
      method: 'POST',
      body: JSON.stringify({
        src: p.src,
        tgt: p.tgt,
        stt: p.stt.id,
        mt: p.mt.id,
        tts: p.tts.id,
        mode: p.mode || state.mode,
        goal: p.goal || state.goal,
        voice_clone: Boolean(p.voice_clone ?? state.voiceClone),
        provider: p.provider || state.activeProviderId,
        strategy: p.strategy || 'agree_short',
      }),
      headers: { 'Content-Type': 'application/json' },
    });
    showToast('Gateway route activated', 'info');
  }

  async function pollJob() {
    if (!state.job) return;
    try {
      const j = await api('/jobs/' + encodeURIComponent(state.job));
      const pFill = $('#pFill'), pText = $('#pText'), prog = $('#planProgress');
      const pct = Math.round((j.progress || 0) * 100);
      if (pFill) {
        pFill.style.width = pct + '%';
        pText.textContent = pct + '%';
      }
      if (prog) prog.hidden = false;
      if (j.state === 'done' || j.state === 'error') {
        showToast(j.state === 'done' ? 'Install complete' : ('Install failed: ' + (j.error || '')), j.state === 'done' ? 'info' : 'error');
        if (prog) prog.hidden = true;
        state.job = null;
        const plan = state.pendingPlan;
        state.pendingPlan = null;
        if (j.state === 'done' && plan) {
          try { await activateRoute(plan); } catch (e) { showToast('Route not activated: ' + e.message, 'error'); }
        }
        loadCatalog();
        return;
      }
      setTimeout(pollJob, 1200);
    } catch (_) {
      state.job = null;
    }
  }

  function profileQ() {
    return state.profile && state.profile !== 'this' ? '&profile=' + encodeURIComponent(state.profile) : '';
  }

  /* ---------- dynamic datalists ---------- */
  function renderEngineDatalists() {
    const dl = $('#dlAllEngines');
    if (!dl) return;
    const engines = new Set([
      'faster_whisper', 'mlx_whisper', 'nemotron', 'parakeet', 'onnx_parakeet', 'voxtral',
      'opus-mt', 'nllb', 'piper', 'omnivoice', 'fish_speech', 'f5_tts', 'e2_tts', 'xtts',
      'nvidia', 'openrouter', 'gemini', 'openai_compatible',
    ]);
    state.models.forEach((m) => { if (m.engine) engines.add(m.engine); });
    state.providers.forEach((p) => { if (p.id) engines.add(p.id); });
    dl.textContent = '';
    engines.forEach((v) => {
      const opt = document.createElement('option');
      opt.value = v;
      dl.appendChild(opt);
    });
  }

  /* ---------- load data ---------- */
  async function loadCatalog() {
    await ensureToken();
    try {
      const [cat, hw, snap] = await Promise.all([
        api('/catalog?stage=&lang=&q=' + profileQ()),
        api('/hardware'),
        api('/config').catch(() => null),
      ]);
      state.hardware = hw;
      state.models = cat.models || [];
      state.languages = cat.languages || [];
      state.profiles = cat.profiles || state.profiles;
      if (snap) applyGatewaySnapshot(snap);
      renderHardware();
      renderLanguages();
      renderGatewayControls();
      renderLandscape();
      renderEngineDatalists();
      await loadPlan();
    } catch (e) {
      showToast('Catalog load failed: ' + e.message, 'error');
      renderHardware();
      renderLanguages();
      renderGatewayControls();
      renderLandscape();
      renderEngineDatalists();
    }
  }

  async function loadPlan() {
    try {
      const qs =
        '?src=' + encodeURIComponent(state.src) +
        '&tgt=' + encodeURIComponent(state.tgt) +
        '&goal=' + encodeURIComponent(state.goal) +
        '&mode=' + encodeURIComponent(state.mode) +
        '&provider=' + encodeURIComponent(state.activeProviderId) +
        profileQ();
      const plan = await api('/route/plan' + qs);
      state.plan = plan;
      renderPlan();
    } catch (_) { /* plan is optional */ }
  }

  async function loadRoute() {
    await ensureToken();
    try {
      state.route = await api('/route');
    } catch (_) { /* ignore */ }
  }

  /* ---------- custom provider adapter form ---------- */
  const provSaveBtn = $('#provSaveBtn');
  if (provSaveBtn) {
    provSaveBtn.addEventListener('click', async () => {
      const msgEl = $('#provMsg');
      if (msgEl) msgEl.textContent = 'Saving provider adapter…';
      try {
        const payload = {
          id: ($('#provId')?.value || '').trim(),
          label: ($('#provLabel')?.value || '').trim(),
          kind: $('#provKind')?.value || 'openai_compatible',
          env_var: ($('#provEnvVar')?.value || '').trim() || null,
          base_url: ($('#provBaseUrl')?.value || '').trim() || null,
          default_model: ($('#provDefaultModel')?.value || '').trim() || 'default',
          stages: ($('#provStages')?.value || 'mt').split(',').map((s) => s.trim()).filter(Boolean),
        };
        const res = await api('/providers', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        state.providers = res.providers || [];
        renderProviders();
        renderEngineDatalists();
        if (msgEl) msgEl.textContent = `Saved adapter "${res.provider.id}".`;
        showToast('Provider adapter saved', 'info');
      } catch (e) {
        if (msgEl) msgEl.textContent = 'Save failed: ' + e.message;
        showToast('Adapter failed: ' + e.message, 'error');
      }
    });
  }

  /* ---------- advanced add & install ---------- */
  const addForm = $('#addForm');
  if (addForm) {
    $('#addSave').addEventListener('click', async () => {
      const msgEl = $('#addMsg');
      const ref = ($('#addRef')?.value || '').trim();
      if (!ref) {
        if (msgEl) msgEl.textContent = t('Enter a Hugging Face repo ID, model ID, or local path.');
        return;
      }
      if (msgEl) msgEl.textContent = 'Registering model…';
      const payload = {
        stage: $('#addStage').value,
        source_kind: $('#addSourceKind')?.value || 'hf',
        engine: ($('#addEngine').value || '').trim() || 'custom',
        languages: $('#addLangs').value.split(',').map((s) => s.trim()).filter(Boolean),
        ref,
        install: Boolean($('#addAutoInstall')?.checked),
      };
      try {
        const res = await api('/models', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        if (res.job_id) {
          state.job = res.job_id;
          pollJob();
        }
        addForm.reset();
        if ($('#addAutoInstall')) $('#addAutoInstall').checked = true;
        if (msgEl) {
          msgEl.textContent = res.job_id
            ? `Registered "${res.model.name}" and started installation.`
            : `Registered "${res.model.name}" in catalog.`;
        }
        showToast('Model added to server catalog', 'info');
        await loadCatalog();
      } catch (e) {
        if (msgEl) msgEl.textContent = 'Save failed: ' + e.message;
        showToast('Add model failed: ' + e.message, 'error');
      }
    });
  }

  /* ---------- UI event wiring ---------- */
  const srcSel = $('#srcLang'), tgtSel = $('#tgtLang');
  if (srcSel) srcSel.addEventListener('change', (e) => { state.src = e.target.value; loadPlan(); });
  if (tgtSel) tgtSel.addEventListener('change', (e) => { state.tgt = e.target.value; loadPlan(); });
  const swap = $('.swap');
  if (swap) {
    swap.addEventListener('click', () => {
      const a = $('#srcLang').value, b = $('#tgtLang').value;
      $('#srcLang').value = b;
      $('#tgtLang').value = a;
      state.src = b;
      state.tgt = a;
      loadPlan();
    });
  }

  const gwModes = $('#gwModes');
  if (gwModes) {
    gwModes.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-mode]');
      if (!btn) return;
      state.mode = btn.dataset.mode;
      renderGatewayControls();
      patchGatewayConfig({ mode: state.mode });
    });
  }

  const gwGoals = $('#gwGoals');
  if (gwGoals) {
    gwGoals.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-goal]');
      if (!btn) return;
      state.goal = btn.dataset.goal;
      state.voiceClone = state.goal === 'voice_clone';
      renderGatewayControls();
      patchGatewayConfig({ goal: state.goal, voice_clone: state.voiceClone });
    });
  }

  const gwProvider = $('#gwProvider');
  if (gwProvider) {
    gwProvider.addEventListener('change', (e) => {
      const pid = e.target.value || 'local_modular';
      state.activeProviderId = pid;
      const prov = state.providers.find((x) => x.id === pid);
      const stages = (prov && prov.stages) || [];
      const providerPatch = { active_provider: pid };
      if (pid === 'local_modular') {
        providerPatch.stt_provider = 'local_modular';
        providerPatch.mt_provider = 'local_modular';
        providerPatch.tts_provider = 'local_modular';
      } else {
        if (stages.includes('stt')) providerPatch.stt_provider = pid;
        if (stages.includes('mt')) providerPatch.mt_provider = pid;
        if (stages.includes('tts')) providerPatch.tts_provider = pid;
      }
      renderProviders();
      patchGatewayConfig({ provider: providerPatch });
    });
  }

  const gwFallback = $('#gwFallback');
  if (gwFallback) {
    gwFallback.addEventListener('change', (e) => {
      state.fallbackToLocal = Boolean(e.target.checked);
      patchGatewayConfig({ provider: { fallback_to_local: state.fallbackToLocal } });
    });
  }

  const gwPresets = $('#gwPresets');
  if (gwPresets) {
    gwPresets.addEventListener('click', async (e) => {
      const btn = e.target.closest('[data-preset]');
      if (!btn) return;
      try {
        const snap = await api('/config/preset/' + encodeURIComponent(btn.dataset.preset), { method: 'POST' });
        applyGatewaySnapshot(snap);
        renderGatewayControls();
        await loadPlan();
        showToast('Preset applied: ' + btn.textContent, 'info');
      } catch (err) {
        showToast('Preset failed: ' + err.message, 'error');
      }
    });
  }

  $('#landRefresh').addEventListener('click', async () => {
    try {
      await api('/catalog/refresh', { method: 'POST' });
      showToast('Catalog refreshed', 'info');
      loadCatalog();
    } catch (e) {
      showToast('Refresh failed: ' + e.message, 'error');
    }
  });

  $$('.tab').forEach((tab) => tab.addEventListener('click', (e) => {
    $$('.tab').forEach((t2) => t2.setAttribute('aria-pressed', 'false'));
    e.currentTarget.setAttribute('aria-pressed', 'true');
    state.tab = e.currentTarget.dataset.stage;
    renderLandscape();
  }));

  $('#profileTabs').addEventListener('click', (e) => {
    const b = e.target.closest('[data-profile]');
    if (!b) return;
    state.profile = b.dataset.profile;
    loadCatalog();
  });

  $('#landSearch').addEventListener('input', (e) => { state.search = e.target.value; renderLandscape(); });
  $('#landLang').addEventListener('change', (e) => { state.landLang = e.target.value; renderLandscape(); });

  loadCatalog();
  loadRoute();

  document.addEventListener('languagechange', () => {
    renderLanguages();
    renderGatewayControls();
    renderPlan();
    renderLandscape();
  });
});
