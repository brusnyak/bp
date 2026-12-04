/* Model router page UI. Talks to /api/* on the local backend; with ?mock=1 it
   reads ui/models/mock/*.json so the page can be previewed without the server.
   Every network call fails soft: the page still renders, errors show inline. */
document.addEventListener('DOMContentLoaded', () => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const t = (s) => (window.i18n ? window.i18n.t(s) : s);
  const MOCK = /[?&]mock=1\b/.test(location.search);

  let state = {
    hardware: null,
    models: [], languages: [], providers: [],
    src: 'en', tgt: 'sk',
    plan: null, route: null,
    tab: 'stt', search: '', landLang: '', profile: 'this', profiles: [],
    job: null,
    activeProviderId: 'local_modular',
  };

  /* ---------- guest token (auto-acquire for real backend) ---------- */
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
    } catch (e) { /* backend may be down; mock mode handles it */ }
  }

  /* ---------- mock fetch ---------- */
  async function mock(path) {
    const r = await fetch(`/ui/models/mock/${path}.json`, { cache: 'no-cache' });
    if (!r.ok) throw new Error(`mock ${path}: ${r.status}`);
    return r.json();
  }

  async function api(path, opts = {}) {
    if (MOCK) {
      const map = {
        '/hardware': 'hardware',
        '/catalog': 'catalog',
        '/route/plan': 'plan',
        '/route': 'route',
      };
      const key = map[path];
      if (key) return mock(key);
      if (path.startsWith('/jobs/')) return mock('jobs');
      throw new Error(`no mock for ${path}`);
    }
    const token = localStorage.getItem('bp_token') || localStorage.getItem('userToken');
    const headers = opts.headers || {};
    if (token) headers.Authorization = `Bearer ${token}`;
    const r = await fetch('/api' + path, { ...opts, headers });
    if (r.status === 401 && token) {   // stale/expired guest token: drop it and retry once
      localStorage.removeItem('bp_token');
      localStorage.removeItem('userToken');
      return api(path, opts);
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
  function showToast(msg, kind = 'info') {
    toast.textContent = msg;
    toast.className = 'toast show ' + kind;
    setTimeout(() => { toast.className = 'toast hidden'; }, 2500);
  }

  /* ---------- hardware ---------- */
  function renderHardware() {
    renderProfileTabs();
    const prof = state.profiles.find((x) => x.key === state.profile);
    const h = state.profile === 'this' || !prof ? (state.hardware || {}) : { cpu_cores: prof.cpu_cores, ram_gb: prof.ram_gb, gpu: prof.gpu, disk_free_gb: null };
    const list = $('#hwList'); list.textContent = '';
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
    if (gpu && gpu.vram_gb != null && gpu.vram_gb >= 4) {
      v.textContent = state.profile === 'this' ? t('This machine has a GPU: the recommended route can use larger models.') : t('Planning for this target: fit labels below are for it, not for this computer.');
    } else if (gpu && gpu.backend === 'mps') {
      v.textContent = t('Apple Silicon: small and medium models run on the GPU or CPU; CUDA-only models are marked too heavy.');
    } else {
      v.textContent = state.profile === 'this' ? t('This machine has no GPU: the recommended route uses small CPU models.') : t('Planning for a CPU-only target: GPU-only models are marked too heavy.');
    }
  }

  function renderProfileTabs() {
    const box = $('#profileTabs'); if (!box) return;
    box.textContent = '';
    const mk = (key, label) => {
      const b = document.createElement('button'); b.type = 'button'; b.dataset.profile = key;
      b.setAttribute('aria-pressed', String(state.profile === key)); b.textContent = label; box.appendChild(b);
    };
    mk('this', t('This computer'));
    state.profiles.forEach((p) => mk(p.key, p.label));
  }

  /* ---------- language picker ---------- */
  function renderLanguages() {
    const srcSel = $('#srcLang'), tgtSel = $('#tgtLang'), landLang = $('#landLang');
    // kept for compatibility; src/tgt now come from plan? No — the plan route uses
    // src/tgt from state. We render selects only if they exist.
    if (!srcSel) return;
    [srcSel, tgtSel].forEach((s) => { s.textContent = ''; });
    landLang.textContent = '';
    { const all = document.createElement('option'); all.value = ''; all.textContent = t('All languages'); landLang.appendChild(all); }
    const seen = new Set();
    state.languages.forEach((l) => {
      if (seen.has(l.code)) return; seen.add(l.code);
      const opt = document.createElement('option');
      opt.value = l.code; opt.textContent = (l.name || l.code.toUpperCase()) + ' (' + l.code + ')';
      const o2 = opt.cloneNode(true);
      srcSel.appendChild(opt); tgtSel.appendChild(o2);
      const lo = document.createElement('option'); lo.value = l.code; lo.textContent = opt.textContent; landLang.appendChild(lo);
    });
    srcSel.value = state.src; tgtSel.value = state.tgt;
  }

  /* ---------- plan ---------- */
  function renderPlan() {
    const empty = $('#planEmpty'), full = $('#planFull');
    if (!state.plan) { if (empty) { empty.hidden = false; full.hidden = true; } return; }
    if (empty) { empty.hidden = true; full.hidden = false; }
    const p = state.plan;
    const chain = $('#chain'); chain.textContent = '';
    const stage = (key, model) => {
      const chip = document.createElement('span');
      chip.className = 'stage-chip' + (model && model.installed ? ' installed' : '');
      chip.textContent = model ? (model.name || model.id) : '—';
      return chip;
    };
    chain.appendChild(stage('stt', p.stt));
    chain.appendChild(makeArrow());
    chain.appendChild(stage('mt', p.mt));
    chain.appendChild(makeArrow());
    chain.appendChild(stage('tts', p.tts));
    $('#planSize').textContent = p.total_mb != null ? '≈ ' + p.total_mb.toFixed(0) + ' MB to download' : '';
    $('#planNote').textContent = p.note || '';
    const btn = $('#planInstall');
    const missing = p.missing || [];
    const complete = !!(p.stt && p.mt && p.tts);
    btn.disabled = !complete;
    btn.textContent = missing.length ? t('Install') + ' ' + missing.length + ' ' + t('missing') + ' · ' + t('use route') : t('Use this route');
    btn.title = complete ? '' : t('No complete route for this pair on this target.');
    btn.onclick = async () => {
      try {
        if (missing.length) {
          const j = await api('/models/install', { method: 'POST', body: JSON.stringify({ ids: missing }), headers: { 'Content-Type': 'application/json' } });
          state.job = j.job_id;
          showToast('Install started', 'info');
          pollJob();
        } else {
          await api('/route', { method: 'POST', body: JSON.stringify({ src: p.src, tgt: p.tgt, stt: p.stt.id, mt: p.mt.id, tts: p.tts.id }), headers: { 'Content-Type': 'application/json' } });
          showToast('Route saved', 'info');
        }
      } catch (e) { showToast('Failed: ' + e.message, 'error'); }
    };
  }
  function makeArrow() {
    const a = document.createElement('span');
    a.className = 'arrow'; a.textContent = '→';
    return a;
  }

  /* ---------- model cards (rows) ---------- */
  function renderLandscape() {
    const list = $('#landList'); list.textContent = '';
    let models = state.models.filter((m) => m.stage === state.tab);
    if (state.landLang) models = models.filter((m) => (m.languages || []).includes(state.landLang));
    if (state.search) {
      const s = state.search.toLowerCase();
      models = models.filter((m) => (m.name + ' ' + m.id + ' ' + m.engine + ' ' + (m.languages || []).join(' ')).toLowerCase().includes(s));
    }
    models.sort((a, b) => (b.recommended ? 1 : 0) - (a.recommended ? 1 : 0) || (a.size_mb || 0) - (b.size_mb || 0));
    if (models.length === 0) { list.textContent = ''; const empty = document.createElement('div'); empty.className = 'empty'; empty.textContent = t('No models match.'); list.appendChild(empty); return; }
    models.forEach((m) => {
      const row = document.createElement('article');
      row.className = 'model-row';
      const head = document.createElement('div'); head.className = 'model-head';
      const h4 = document.createElement('h4'); h4.textContent = m.name || m.id; head.appendChild(h4);
      const engine = document.createElement('span'); engine.className = 'engine'; engine.textContent = m.engine; head.appendChild(engine);
      if (m.installed) { const chip = document.createElement('span'); chip.className = 'chip ok'; chip.textContent = t('Installed'); head.appendChild(chip); }
      const fitText = { good: t('Runs well'), ok: t('Runs'), 'too-heavy': t('Too heavy') }[m.fit] || m.fit;
      const fitCls = { good: 'ok', ok: 'warn', 'too-heavy': 'bad' }[m.fit] || '';
      const basis = m.fit_basis === 'measured' ? t('measured') : (m.fit_basis === 'untested' ? t('not tested on this target') : t('from specs'));
      const fitBadge = document.createElement('span'); fitBadge.className = 'chip ' + fitCls; fitBadge.textContent = fitText + ' · ' + basis; head.appendChild(fitBadge);
      if (m.recommended) { const chip = document.createElement('span'); chip.className = 'chip accent'; chip.textContent = t('Recommended'); head.appendChild(chip); }
      row.appendChild(head);
      const meta = document.createElement('div'); meta.className = 'model-meta';
      if (m.size_mb != null) { const span = document.createElement('span'); span.textContent = m.size_mb.toFixed(0) + ' MB'; meta.appendChild(span); }
      const devs = document.createElement('span'); devs.textContent = (m.devices || []).join(' · '); meta.appendChild(devs);
      if (m.streaming) { const span = document.createElement('span'); span.textContent = 'streaming'; meta.appendChild(span); }
      if (m.clone) { const span = document.createElement('span'); span.textContent = 'cloning'; meta.appendChild(span); }
      row.appendChild(meta);
      const actions = document.createElement('div'); actions.className = 'model-actions';
      if (m.installed) { const b = document.createElement('button'); b.className = 'btn btn-primary'; b.dataset.act = 'use'; b.dataset.id = m.id; b.textContent = t('Use'); actions.appendChild(b); }
      else { const b = document.createElement('button'); b.className = 'btn'; b.dataset.act = 'install'; b.dataset.id = m.id; b.textContent = t('Install'); actions.appendChild(b); }
      const bRem = document.createElement('button'); bRem.className = 'btn'; bRem.dataset.act = 'remove'; bRem.dataset.id = m.id; bRem.disabled = !!m.installed; bRem.textContent = t('Remove'); actions.appendChild(bRem);
      row.appendChild(actions);
      if (m.licence) { const p = document.createElement('p'); p.className = 'licence'; p.textContent = t('Licence') + ': '; const a = document.createElement('a'); a.href = m.licence.url || '#'; a.target = '_blank'; a.rel = 'noopener'; a.textContent = m.licence.label; p.appendChild(a); row.appendChild(p); }
      if (m.when) { const p = document.createElement('p'); p.className = 'model-when'; p.textContent = m.when; row.appendChild(p); }
      else if (m.why) { const p = document.createElement('p'); p.className = 'model-when'; p.textContent = m.why; row.appendChild(p); }
      if (m.avoid_when) { const p = document.createElement('p'); p.className = 'model-avoid'; p.textContent = t('Avoid when') + ': ' + m.avoid_when; row.appendChild(p); }
      const measured = (m.measured || []).slice(0, 4);
      if (measured.length > 0) {
        const factsDiv = document.createElement('div'); factsDiv.className = 'model-facts';
        measured.forEach((x) => {
          const chip = document.createElement('span'); chip.className = 'chip';
          chip.title = x.source || '';
          chip.textContent = (x.hardware || x.device || '') + ': ' + x.metric + ' ' + x.value;
          factsDiv.appendChild(chip);
        });
        row.appendChild(factsDiv);
      }
      const pNote = document.createElement('p'); pNote.className = 'model-note'; pNote.textContent = m.notes || ''; row.appendChild(pNote);
      list.appendChild(row);
    });
  }
  $('#landList').addEventListener('click', (e) => {
    const b = e.target.closest('[data-act]'); if (!b) return;
    const id = b.dataset.id; const act = b.dataset.act;
    if (act === 'install') { installModel([id]); }
    else if (act === 'remove') { removeModel(id); }
    else if (act === 'use') { useInstalledModel(id); }
  });

  async function useInstalledModel(id) {
    const model = state.models.find((m) => m.id === id);
    if (!model) return;
    const patch = { engines: {}, provider: {} };
    if (model.stage === 'stt') {
      if (model.engine) patch.engines.stt_engine = model.engine;
      patch.engines.stt_model = model.id;
      setVal('cfgSttEngine', model.engine || 'faster_whisper');
      setVal('cfgSttModel', model.id);
    } else if (model.stage === 'mt') {
      patch.engines.mt_engine = model.engine || model.id;
      setVal('cfgMtEngine', patch.engines.mt_engine);
    } else if (model.stage === 'tts') {
      patch.engines.tts_engine = model.engine || model.id;
      setVal('cfgTtsEngine', patch.engines.tts_engine);
    } else if (model.stage === 'unified') {
      patch.engines.stt_engine = model.engine || model.id;
      patch.engines.stt_model = model.id;
      patch.engines.mt_engine = model.engine || model.id;
      patch.engines.tts_engine = model.engine || model.id;
      if (state.providers.some((p) => p.id === model.engine)) {
        patch.provider.active_provider = model.engine;
      }
    }
    if (model.source && model.source.kind === 'provider' && state.providers.some((p) => p.id === model.engine)) {
      patch.provider.active_provider = model.engine;
    }
    if (Object.keys(patch.provider).length === 0) delete patch.provider;
    if (Object.keys(patch.engines).length === 0) delete patch.engines;

    try {
      const snap = await api('/config', {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      });
      renderRuntimeConfig(snap);
      renderProviders();
      showToast('Active route updated to ' + (model.name || model.id), 'info');
    } catch (e) {
      showToast('Failed to activate model: ' + e.message, 'error');
    }
  }

  /* ---------- install / remove ---------- */
  async function installModel(ids) {
    try {
      const j = await api('/models/install', { method: 'POST', body: JSON.stringify({ ids }), headers: { 'Content-Type': 'application/json' } });
      state.job = j.job_id; showToast('Install queued', 'info'); pollJob();
    } catch (e) { showToast('Install failed: ' + e.message, 'error'); }
  }
  async function removeModel(id) {
    if (!confirm(t('Remove this model?'))) return;
    try {
      await api('/models/' + encodeURIComponent(id), { method: 'DELETE' });
      showToast('Removed', 'info');
      loadCatalog();
    } catch (e) { showToast('Remove failed: ' + e.message, 'error'); }
  }

  /* ---------- job polling ---------- */
  async function pollJob() {
    if (!state.job) return;
    try {
      const j = await api('/jobs/' + encodeURIComponent(state.job));
      const pFill = $('#pFill'), pText = $('#pText'), prog = $('#planProgress');
      const pct = Math.round((j.progress || 0) * 100);
      if (pFill) { pFill.style.width = pct + '%'; pText.textContent = pct + '%'; }
      if (prog) { prog.hidden = false; }
      const btn = $('#planInstall');
      if (j.state === 'done' || j.state === 'error') {
        showToast(j.state === 'done' ? 'Install complete' : ('Install failed: ' + (j.error || '')), j.state === 'done' ? 'info' : 'error');
        if (prog) prog.hidden = true;
        state.job = null;
        loadCatalog();
        return;
      }
      setTimeout(pollJob, 1200);
    } catch (e) { state.job = null; }
  }

  function profileQ() { return state.profile && state.profile !== 'this' ? '&profile=' + encodeURIComponent(state.profile) : ''; }

  /* ---------- dynamic datalists & providers ---------- */
  function fillDatalist(id, values) {
    const dl = $('#' + id);
    if (!dl) return;
    dl.textContent = '';
    const unique = Array.from(new Set(values.filter(Boolean)));
    unique.forEach((v) => {
      const opt = document.createElement('option');
      opt.value = v;
      dl.appendChild(opt);
    });
  }

  function renderEngineDatalists() {
    const sttEngines = ['faster_whisper', 'mlx_whisper', 'nemotron', 'parakeet', 'onnx_parakeet', 'voxtral', 'gemini_live', 'openai_whisper'];
    const sttModels = ['tiny', 'base', 'small', 'medium', 'large-v3-turbo', 'gemini-2.5-flash', 'whisper-1'];
    const mtEngines = ['opus-mt', 'ctranslate2', 'nllb', 'hybrid', 'gemini_live', 'openai_compatible'];
    const ttsEngines = ['piper', 'piper_sk_personal', 'piper_personal_v2', 'fish_speech', 'omnivoice', 'gemini_live', 'xtts', 'coqui', 'f5', 'e2'];

    state.models.forEach((m) => {
      if (m.stage === 'stt') {
        if (m.engine) sttEngines.push(m.engine);
        if (m.id) sttModels.push(m.id);
      } else if (m.stage === 'mt') {
        if (m.engine) mtEngines.push(m.engine);
        if (m.id) mtEngines.push(m.id);
      } else if (m.stage === 'tts') {
        if (m.engine) ttsEngines.push(m.engine);
        if (m.id) ttsEngines.push(m.id);
      } else if (m.stage === 'unified') {
        if (m.engine) { sttEngines.push(m.engine); mtEngines.push(m.engine); ttsEngines.push(m.engine); }
        if (m.id) sttModels.push(m.id);
      }
    });

    state.providers.forEach((p) => {
      const stages = p.stages || [];
      if (stages.includes('stt') || stages.includes('unified')) {
        sttEngines.push(p.id);
        if (p.default_model) sttModels.push(p.default_model);
      }
      if (stages.includes('mt') || stages.includes('unified')) mtEngines.push(p.id);
      if (stages.includes('tts') || stages.includes('unified')) ttsEngines.push(p.id);
    });

    fillDatalist('dlSttEngines', sttEngines);
    fillDatalist('dlSttModels', sttModels);
    fillDatalist('dlMtEngines', mtEngines);
    fillDatalist('dlTtsEngines', ttsEngines);
    fillDatalist('dlAllEngines', [...sttEngines, ...mtEngines, ...ttsEngines]);
  }

  function renderProviders() {
    const sel = $('#cfgActiveProvider');
    const box = $('#providerList');
    if (sel) {
      const prev = sel.value || state.activeProviderId || 'local_modular';
      sel.textContent = '';
      (state.providers.length ? state.providers : [{ id: 'local_modular', label: 'Local Modular' }]).forEach((p) => {
        const opt = document.createElement('option');
        opt.value = p.id;
        opt.textContent = `${p.label} (${p.id})`;
        sel.appendChild(opt);
      });
      if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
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
      chip.textContent = p.configured ? t('Configured') : (p.env_var ? `Set ${p.env_var}` : t('Setup needed'));
      head.appendChild(chip);
      card.appendChild(head);

      const meta = document.createElement('div');
      meta.className = 'provider-card-meta';
      const line1 = document.createElement('span');
      line1.textContent = p.ready_reason || p.notes || '';
      meta.appendChild(line1);
      const line2 = document.createElement('span');
      line2.textContent = `Stages: ${(p.stages || []).join(', ')} · Model: ${p.default_model}`;
      meta.appendChild(line2);
      if (p.env_var) {
        const line3 = document.createElement('span');
        line3.textContent = `Server env var: ${p.env_var}`;
        meta.appendChild(line3);
      }
      card.appendChild(meta);

      if (!p.builtin) {
        const rm = document.createElement('button');
        rm.type = 'button';
        rm.className = 'btn';
        rm.textContent = t('Remove adapter');
        rm.addEventListener('click', async () => {
          try {
            const res = await api('/providers/' + encodeURIComponent(p.id), { method: 'DELETE' });
            state.providers = res.providers || [];
            renderProviders();
            renderEngineDatalists();
            showToast('Removed adapter ' + p.id, 'info');
          } catch (err) {
            showToast('Remove failed: ' + err.message, 'error');
          }
        });
        card.appendChild(rm);
      }
      box.appendChild(card);
    });
  }

  /* ---------- load data ---------- */
  async function loadCatalog() {
    await ensureToken();
    try {
      const [cat, hw, prov] = await Promise.all([
        api('/catalog?stage=&lang=&q=' + profileQ()),
        api('/hardware'),
        MOCK ? Promise.resolve({ providers: [] }) : api('/providers').catch(() => ({ providers: [] })),
      ]);
      state.hardware = hw;
      state.models = cat.models || [];
      state.languages = cat.languages || [];
      state.profiles = cat.profiles || state.profiles;
      state.providers = prov.providers || state.providers;
      if (prov.active && prov.active.active_provider) {
        state.activeProviderId = prov.active.active_provider;
      }
      renderHardware(); renderLanguages(); renderLandscape(); renderProviders(); renderEngineDatalists();
      loadPlan();
    } catch (e) {
      showToast('Catalog load failed: ' + e.message, 'error');
      renderHardware(); renderLanguages(); renderLandscape(); renderProviders(); renderEngineDatalists();
    }
  }
  async function loadPlan() {
    try {
      const plan = await api('/route/plan?src=' + encodeURIComponent(state.src) + '&tgt=' + encodeURIComponent(state.tgt) + profileQ());
      state.plan = plan; renderPlan();
    } catch (e) { /* plan is optional */ }
  }
  async function loadRoute() {
    await ensureToken();
    try { state.route = await api('/route'); } catch (e) { /* ignore */ }
  }

  /* ---------- register custom provider adapter ---------- */
  const provSaveBtn = $('#provSaveBtn');
  if (provSaveBtn) {
    provSaveBtn.addEventListener('click', async () => {
      const msgEl = $('#provMsg');
      if (msgEl) msgEl.textContent = 'Registering adapter…';
      try {
        const payload = {
          id: ($('#provId')?.value || '').trim(),
          label: ($('#provLabel')?.value || '').trim(),
          kind: $('#provKind')?.value || 'openai_compatible',
          env_var: ($('#provEnvVar')?.value || '').trim() || null,
          base_url: ($('#provBaseUrl')?.value || '').trim() || null,
          default_model: ($('#provDefaultModel')?.value || '').trim() || 'default',
          stages: ($('#provStages')?.value || 'mt, tts').split(',').map((s) => s.trim()).filter(Boolean),
        };
        const res = await api('/providers', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        state.providers = res.providers || [];
        renderProviders();
        renderEngineDatalists();
        if (msgEl) msgEl.textContent = `Registered adapter "${res.provider.id}".`;
        showToast('Provider adapter registered', 'info');
      } catch (e) {
        if (msgEl) msgEl.textContent = 'Registration failed: ' + e.message;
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
        if (msgEl) msgEl.textContent = res.job_id
          ? `Registered "${res.model.name}" and started installation.`
          : `Registered "${res.model.name}" in catalog.`;
        showToast('Model added to server catalog', 'info');
        await loadCatalog();
      } catch (e) {
        if (msgEl) msgEl.textContent = 'Save failed: ' + e.message;
        showToast('Add model failed: ' + e.message, 'error');
      }
    });
  }

  /* ---------- wiring ---------- */
  const srcSel = $('#srcLang'), tgtSel = $('#tgtLang');
  if (srcSel) srcSel.addEventListener('change', (e) => { state.src = e.target.value; loadPlan(); });
  if (tgtSel) tgtSel.addEventListener('change', (e) => { state.tgt = e.target.value; loadPlan(); });
  const swap = $('.swap');
  if (swap) swap.addEventListener('click', () => { const a = $('#srcLang').value, b = $('#tgtLang').value; $('#srcLang').value = b; $('#tgtLang').value = a; state.src = b; state.tgt = a; loadPlan(); });
  $('#landRefresh').addEventListener('click', async () => {
    try { await api('/catalog/refresh', { method: 'POST' }); showToast('Catalog refreshed', 'info'); loadCatalog(); }
    catch (e) { showToast('Refresh failed: ' + e.message, 'error'); }
  });
  $$('.tab').forEach((tab) => tab.addEventListener('click', (e) => {
    $$('.tab').forEach((t2) => t2.setAttribute('aria-pressed', 'false'));
    e.currentTarget.setAttribute('aria-pressed', 'true');
    state.tab = e.currentTarget.dataset.stage; renderLandscape();
  }));
  $('#profileTabs').addEventListener('click', (e) => {
    const b = e.target.closest('[data-profile]'); if (!b) return;
    state.profile = b.dataset.profile; loadCatalog();
  });
  $('#landSearch').addEventListener('input', (e) => { state.search = e.target.value; renderLandscape(); });
  $('#landLang').addEventListener('change', (e) => { state.landLang = e.target.value; renderLandscape(); });

  /* ---------- runtime & agent config ---------- */
  function setVal(id, v) { const el = $('#' + id); if (el && v !== undefined && v !== null) el.value = String(v); }
  function setChk(id, v) { const el = $('#' + id); if (el && typeof v === 'boolean') el.checked = v; }

  function renderRuntimeConfig(snapshot) {
    if (!snapshot || !snapshot.config) return;
    const c = snapshot.config;
    const p = c.pipeline || {}, v = c.vad || {}, e = c.engines || {}, rm = c.rooms || {}, prv = c.provider || {};

    if (prv.active_provider) {
      state.activeProviderId = prv.active_provider;
      setVal('cfgActiveProvider', prv.active_provider);
    }
    setChk('cfgFallbackLocal', prv.fallback_to_local);
    const ep = $('#cfgCustomEndpoint');
    if (ep) ep.value = prv.custom_endpoint || '';
    renderProviders();

    setVal('cfgStrategy', p.default_strategy);
    setVal('cfgIncrStep', p.incr_step_s);
    setVal('cfgIncrMaxWait', p.incr_max_wait_s);
    setChk('cfgIncremental', p.incremental);
    setChk('cfgProsody', p.prosody);
    setChk('cfgLogSessions', p.log_sessions);

    setChk('cfgVadEnabled', v.enabled);
    setVal('cfgVadAggressiveness', v.aggressiveness);
    setVal('cfgVadRms', v.speech_rms_threshold);
    setVal('cfgVadSilence', v.silence_timeout_ms);
    setVal('cfgVadMaxSeg', v.max_segment_ms);
    setVal('cfgVadPartial', v.partial_interval_ms);

    setVal('cfgSttEngine', e.stt_engine);
    setVal('cfgSttModel', e.stt_model);
    setVal('cfgSkSttModel', e.sk_stt_model);
    setVal('cfgMtEngine', e.mt_engine);
    setVal('cfgTtsEngine', e.tts_engine);
    setVal('cfgDevice', e.device);
    setVal('cfgMtDevice', e.mt_device);
    setVal('cfgComputeType', e.compute_type);

    setVal('cfgRoomLabel', rm.room_label);
    setVal('cfgRoomMode', rm.default_room_mode);
    setVal('cfgMaxSpeakers', rm.max_speakers);
    setVal('cfgMaxListeners', rm.max_listeners);
    setChk('cfgTtsPerLang', rm.tts_per_lang);

    const presetsBox = $('#cfgPresets');
    if (presetsBox && Array.isArray(snapshot.presets)) {
      presetsBox.textContent = '';
      snapshot.presets.forEach((pr) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'btn';
        b.textContent = pr.label;
        b.title = pr.description || pr.id;
        b.dataset.preset = pr.id;
        presetsBox.appendChild(b);
      });
    }

    const preview = $('#cfgJsonPreview');
    if (preview) preview.textContent = JSON.stringify(snapshot, null, 2);
    const curl = $('#cfgCurlExample');
    if (curl) {
      curl.textContent =
        `curl -X PATCH ${location.origin}/api/config \\\n` +
        `  -H "Content-Type: application/json" \\\n` +
        `  -d '{"preset":"gemini_live_byok","vad.silence_timeout_ms":420,"rooms.room_label":"${(rm.room_label || 'Hybrid Meeting Room').replace(/'/g, '')}"}'`;
    }
  }

  function readRuntimeConfigPayload() {
    const customEp = ($('#cfgCustomEndpoint')?.value || '').trim();
    return {
      provider: {
        active_provider: $('#cfgActiveProvider')?.value || 'local_modular',
        fallback_to_local: Boolean($('#cfgFallbackLocal')?.checked),
        custom_endpoint: customEp || null,
      },
      pipeline: {
        default_strategy: $('#cfgStrategy')?.value || 'agree',
        incremental: Boolean($('#cfgIncremental')?.checked),
        incr_step_s: Number($('#cfgIncrStep')?.value || 0.35),
        incr_max_wait_s: Number($('#cfgIncrMaxWait')?.value || 2.5),
        prosody: Boolean($('#cfgProsody')?.checked),
        log_sessions: Boolean($('#cfgLogSessions')?.checked),
      },
      vad: {
        enabled: Boolean($('#cfgVadEnabled')?.checked),
        aggressiveness: Math.round(Number($('#cfgVadAggressiveness')?.value ?? 3)),
        speech_rms_threshold: Number($('#cfgVadRms')?.value || 0.012),
        silence_timeout_ms: Math.round(Number($('#cfgVadSilence')?.value || 450)),
        max_segment_ms: Math.round(Number($('#cfgVadMaxSeg')?.value || 2800)),
        partial_interval_ms: Math.round(Number($('#cfgVadPartial')?.value || 600)),
      },
      engines: {
        stt_engine: ($('#cfgSttEngine')?.value || 'faster_whisper').trim(),
        stt_model: ($('#cfgSttModel')?.value || 'base').trim(),
        sk_stt_model: ($('#cfgSkSttModel')?.value || 'small').trim(),
        mt_engine: ($('#cfgMtEngine')?.value || 'opus-mt').trim(),
        tts_engine: ($('#cfgTtsEngine')?.value || 'piper').trim(),
        device: $('#cfgDevice')?.value || 'auto',
        mt_device: $('#cfgMtDevice')?.value || 'auto',
        compute_type: $('#cfgComputeType')?.value || 'int8',
      },
      route: {
        source_lang: state.src || 'en',
        target_lang: state.tgt || 'sk',
      },
      rooms: {
        room_label: ($('#cfgRoomLabel')?.value || 'Hybrid Meeting Room').trim(),
        default_room_mode: $('#cfgRoomMode')?.value || 'hybrid',
        max_speakers: Math.round(Number($('#cfgMaxSpeakers')?.value || 12)),
        max_listeners: Math.round(Number($('#cfgMaxListeners')?.value || 120)),
        tts_per_lang: Boolean($('#cfgTtsPerLang')?.checked),
      },
    };
  }

  async function loadRuntimeConfig() {
    if (MOCK) return;
    try {
      const snap = await api('/config');
      renderRuntimeConfig(snap);
      if (snap.config && snap.config.route) {
        if (snap.config.route.source_lang) state.src = snap.config.route.source_lang;
        if (snap.config.route.target_lang) state.tgt = snap.config.route.target_lang;
      }
    } catch (e) {
      const st = $('#cfgStatus');
      if (st) st.textContent = 'Config unavailable: ' + e.message;
    }
  }

  const cfgPresets = $('#cfgPresets');
  if (cfgPresets) {
    cfgPresets.addEventListener('click', async (e) => {
      const btn = e.target.closest('[data-preset]');
      if (!btn) return;
      const st = $('#cfgStatus');
      if (st) st.textContent = 'Applying preset…';
      try {
        const snap = await api('/config/preset/' + encodeURIComponent(btn.dataset.preset), { method: 'POST' });
        renderRuntimeConfig(snap);
        if (st) st.textContent = 'Applied preset: ' + btn.textContent;
        showToast('Preset applied: ' + btn.textContent, 'info');
      } catch (err) {
        if (st) st.textContent = 'Preset failed: ' + err.message;
        showToast('Preset failed: ' + err.message, 'error');
      }
    });
  }

  const cfgSaveBtn = $('#cfgSaveBtn');
  if (cfgSaveBtn) {
    cfgSaveBtn.addEventListener('click', async () => {
      const st = $('#cfgStatus');
      if (st) st.textContent = 'Saving…';
      try {
        const snap = await api('/config', {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(readRuntimeConfigPayload()),
        });
        renderRuntimeConfig(snap);
        if (st) st.textContent = 'Saved live configuration.';
        showToast('Configuration saved', 'info');
      } catch (err) {
        if (st) st.textContent = 'Save failed: ' + err.message;
        showToast('Save failed: ' + err.message, 'error');
      }
    });
  }

  const cfgResetBtn = $('#cfgResetBtn');
  if (cfgResetBtn) {
    cfgResetBtn.addEventListener('click', async () => {
      const st = $('#cfgStatus');
      if (st) st.textContent = 'Resetting…';
      try {
        const snap = await api('/config/reset', { method: 'POST' });
        renderRuntimeConfig(snap);
        if (st) st.textContent = 'Reset to environment defaults.';
        showToast('Configuration reset', 'info');
      } catch (err) {
        if (st) st.textContent = 'Reset failed: ' + err.message;
        showToast('Reset failed: ' + err.message, 'error');
      }
    });
  }

  const cfgCopyCurlBtn = $('#cfgCopyCurlBtn');
  if (cfgCopyCurlBtn) {
    cfgCopyCurlBtn.addEventListener('click', async () => {
      const text = $('#cfgCurlExample')?.textContent || '';
      if (!text) return;
      try {
        await navigator.clipboard.writeText(text);
        showToast('Copied curl command', 'info');
      } catch (_) {}
    });
  }

  loadRuntimeConfig().finally(() => {
    loadCatalog();
    loadRoute();
  });

  /* back-to-live link: keep ?v token consistent */

  /* i18n hook: re-render text on language change */
  document.addEventListener('languagechange', () => { renderLanguages(); renderPlan(); renderLandscape(); });
});

function escapeHtml(s) { return String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]); }
