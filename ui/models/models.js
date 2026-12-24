document.addEventListener('DOMContentLoaded', () => {
  const $ = (id) => document.getElementById(id);

  let guestToken = localStorage.getItem('userToken') || localStorage.getItem('bp_token') || '';
  let detectedHardware = null;
  let currentPlan = null;
  let cableTested = false;
  let routePrepared = false;

  const CABLE_GUIDES = {
    mac: [
      'Install BlackHole 2ch (brew install blackhole-2ch) once on macOS.',
      'Select BlackHole 2ch as Output below and press "Send test tone".',
      'In Zoom, Teams, Meet, or OBS, choose BlackHole 2ch as Microphone.',
    ],
    win: [
      'Install VB-CABLE Virtual Audio Device once and reboot if prompted.',
      'Select CABLE Input (VB-Audio Virtual Cable) below and send the test tone.',
      'In your meeting software, pick CABLE Output as the incoming microphone.',
    ],
    linux: [
      'Create a PipeWire/PulseAudio null sink: pactl load-module module-null-sink sink_name=bp_virtual.',
      'Select Monitor / bp_virtual below and verify signal with the test tone.',
      'Route Monitor of bp_virtual as the meeting microphone input (for OBS or Zoom).',
    ],
  };

  async function ensureToken() {
    if (guestToken) return guestToken;
    try {
      const res = await fetch('/api/guest', { method: 'POST' });
      if (res.ok) {
        const d = await res.json();
        guestToken = d.token;
        localStorage.setItem('userToken', guestToken);
        localStorage.setItem('bp_token', guestToken);
      }
    } catch {
      // non-fatal
    }
    return guestToken;
  }

  function authHeaders() {
    return guestToken
      ? { 'Content-Type': 'application/json', Authorization: `Bearer ${guestToken}` }
      : { 'Content-Type': 'application/json' };
  }

  function renderCableGuide(osKey) {
    document.querySelectorAll('.cable-tab').forEach((btn) => {
      btn.setAttribute('aria-selected', String(btn.dataset.os === osKey));
    });
    const list = $('cableInstructions');
    list.replaceChildren();
    (CABLE_GUIDES[osKey] || CABLE_GUIDES.mac).forEach((step) => {
      const li = document.createElement('li');
      li.textContent = step;
      list.appendChild(li);
    });
  }

  document.querySelectorAll('.cable-tab').forEach((btn) => {
    btn.addEventListener('click', () => renderCableGuide(btn.dataset.os));
  });

  function detectDefaultOsTab(hwOs) {
    const s = String(hwOs || navigator.platform || '').toLowerCase();
    if (s.includes('win')) return 'win';
    if (s.includes('linux')) return 'linux';
    return 'mac';
  }

  async function loadHardwareAndPlan() {
    const profile = $('profileSelect').value || 'this';
    const src = $('setupSrcLang').value;
    const tgt = $('setupTgtLang').value;
    const goal = $('setupGoal').value;
    const provider = $('setupProvider').value;

    await ensureToken();
    const hw = await window.BPSetupState.fetchHardwareSafe();
    if (hw) {
      detectedHardware = hw;
      $('hwOs').textContent = `${hw.os} (${hw.arch})`;
      $('hwCpu').textContent = `${hw.cpu_cores} cores`;
      $('hwRam').textContent = `${hw.ram_gb} GB`;
      $('hwGpu').textContent = hw.gpu && hw.gpu.name ? `${hw.gpu.name}${hw.gpu.vram_gb ? ` (${hw.gpu.vram_gb} GB)` : ''}` : (hw.gpu?.backend || 'CPU only').toUpperCase();
      renderCableGuide(detectDefaultOsTab(hw.os));
    }

    try {
      const params = new URLSearchParams({ src, tgt, goal, provider, profile });
      const res = await fetch(`/api/route/plan?${params.toString()}`, { cache: 'no-store', headers: authHeaders() });
      if (res.ok) {
        currentPlan = await res.json();
        renderPlan(currentPlan);
      }
    } catch {
      $('recHeadline').textContent = 'Could not fetch route plan from server.';
    }

    updateCalibrationBanner();
  }

  function renderPlan(plan) {
    $('recHeadline').textContent = `Recommended route: ${plan.src.toUpperCase()} → ${plan.tgt.toUpperCase()} (${plan.strategy || 'agree'} strategy)`;
    $('recWhy').textContent = plan.note || 'Selected for your current processing unit.';
    const container = $('recStages');
    container.replaceChildren();
    const stages = [
      { kind: 'STT · Recognition', model: plan.stt },
      { kind: 'MT · Translation', model: plan.mt },
      { kind: 'TTS · Voice', model: plan.tts },
    ];
    stages.forEach(({ kind, model }) => {
      const box = document.createElement('div');
      box.className = 'rec-stage';
      const k = document.createElement('span');
      k.className = 'rec-stage-kind';
      k.textContent = kind;
      const n = document.createElement('span');
      n.className = 'rec-stage-name';
      n.textContent = model ? model.name : 'Fallback';
      const note = document.createElement('span');
      note.className = 'rec-stage-note';
      note.textContent = model ? `${model.engine} · ${model.installed ? 'Ready' : `${model.size_mb || 0} MB install`}` : 'Standard';
      box.append(k, n, note);
      container.appendChild(box);
    });
  }

  function updateCalibrationBanner() {
    const isCal = window.BPSetupState.isCalibratedFor(detectedHardware);
    const saved = window.BPSetupState.readCalibration();
    const heading = $('calibrationHeading');
    const summary = $('calibrationSummary');
    const resetBtn = $('resetCalibrationBtn');
    if (isCal && saved) {
      heading.textContent = 'Environment calibrated and ready';
      summary.textContent = `Verified ${new Date(saved.updatedAt).toLocaleString()} · ${String(saved.src || 'en').toUpperCase()} → ${String(saved.tgt || 'sk').toUpperCase()} (${saved.provider || 'local_modular'}). Future opens go straight to Live.`;
      resetBtn.hidden = false;
    } else {
      heading.textContent = 'One-time device setup required';
      summary.textContent = 'Confirm your route and audio cable once for this processing unit. Every session afterward opens directly into Live translation.';
      resetBtn.hidden = true;
    }
  }

  async function refreshCatalogAndProviders() {
    const q = $('catalogSearch').value.trim();
    const stage = $('catalogStage').value;
    const profile = $('profileSelect').value || 'this';
    await ensureToken();
    try {
      const [catRes, provRes] = await Promise.all([
        fetch(`/api/catalog?${new URLSearchParams({ q, stage, profile }).toString()}`, { cache: 'no-store', headers: authHeaders() }),
        fetch('/api/providers', { cache: 'no-store' }),
      ]);
      if (catRes.ok) {
        const cat = await catRes.json();
        renderCatalogRows(cat.models || []);
      }
      if (provRes.ok) {
        const prov = await provRes.json();
        renderProviders(prov.providers || []);
      }
    } catch {
      // ignore transient errors
    }
  }

  function renderProviders(providers) {
    const list = $('providerList');
    list.replaceChildren();
    providers.forEach((p) => {
      const item = document.createElement('div');
      item.className = 'provider-item';
      const meta = document.createElement('div');
      meta.className = 'provider-meta';
      const title = document.createElement('strong');
      title.textContent = p.label;
      const desc = document.createElement('span');
      desc.textContent = `${p.ready_reason || ''} · Stages: ${(p.stages || []).join(', ').toUpperCase()}`;
      meta.append(title, desc);

      const probeBtn = document.createElement('button');
      probeBtn.type = 'button';
      probeBtn.className = 'btn';
      probeBtn.textContent = 'Probe';
      probeBtn.addEventListener('click', async () => {
        probeBtn.disabled = true;
        probeBtn.textContent = 'Testing…';
        await ensureToken();
        try {
          const r = await fetch(`/api/providers/${encodeURIComponent(p.id)}/test`, {
            method: 'POST',
            headers: authHeaders(),
          });
          const data = await r.json();
          desc.textContent = `${data.reachable ? 'Connected' : 'Unavailable'}: ${data.probe_detail || data.ready_reason}`;
        } catch {
          desc.textContent = 'Probe failed';
        } finally {
          probeBtn.disabled = false;
          probeBtn.textContent = 'Probe';
        }
      });

      item.append(meta, probeBtn);
      list.appendChild(item);
    });
  }

  function renderCatalogRows(models) {
    const tbody = $('catalogRows');
    tbody.replaceChildren();
    if (!models || models.length === 0) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 6;
      td.textContent = 'No models match your current filter.';
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }
    models.slice(0, 40).forEach((m) => {
      const tr = document.createElement('tr');
      const langs = (m.languages || []).slice(0, 6).join(', ').toUpperCase() + ((m.languages || []).length > 6 ? '…' : '');
      const cells = [
        m.name,
        String(m.stage || '').toUpperCase(),
        langs || (m.pair || '—').toUpperCase(),
        m.size_mb ? `${m.size_mb} MB` : 'Cloud',
        `${m.fit || 'ok'} (${m.fit_basis || 'specs'})`,
        m.licence?.label || 'Check model card',
      ];
      cells.forEach((text, i) => {
        const td = document.createElement('td');
        if (i === 3) td.className = 'mono-cell';
        td.textContent = text;
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  }

  async function runSelfTest() {
    await ensureToken();
    const src = $('setupSrcLang').value;
    const tgt = $('setupTgtLang').value;
    const goal = $('setupGoal').value;
    const provider = $('setupProvider').value;
    $('routeInstallStatus').textContent = 'Running end-to-end loopback latency test…';
    try {
      const res = await fetch('/api/pipeline/selftest', {
        method: 'POST',
        headers: authHeaders(),
        body: JSON.stringify({ src, tgt, goal, provider }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const m = data.metrics || {};
      $('selftestTiles').hidden = false;
      $('testSttVal').textContent = `${(m.stt_time || 0).toFixed(2)}s`;
      $('testMtVal').textContent = `${(m.mt_time || 0).toFixed(2)}s`;
      $('testTtsVal').textContent = `${(m.tts_time || 0).toFixed(2)}s`;
      $('testTotVal').textContent = `${(m.total_latency || 0).toFixed(2)}s`;
      $('routeInstallStatus').textContent = `Loopback verified: "${data.transcribed}" → "${data.translated}"`;
      $('routeInstallStatus').className = 'hint status-ok';
      routePrepared = true;
    } catch (err) {
      $('routeInstallStatus').textContent = `Self-test failed: ${err.message}`;
      $('routeInstallStatus').className = 'hint status-bad';
    }
  }

  $('prepareRouteBtn').addEventListener('click', async () => {
    await ensureToken();
    const src = $('setupSrcLang').value;
    const tgt = $('setupTgtLang').value;
    const goal = $('setupGoal').value;
    const provider = $('setupProvider').value;
    const strategy = goal === 'accuracy' ? 'phrase' : goal === 'near_realtime' ? 'agree_short' : 'agree';

    $('prepareRouteBtn').disabled = true;
    $('installProgressWrap').hidden = false;
    $('installProgressFill').style.width = '20%';
    $('routeInstallStatus').textContent = 'Preparing route assets and syncing runtime config…';
    $('routeInstallStatus').className = 'hint';

    try {
      const missingIds = (currentPlan && Array.isArray(currentPlan.missing)) ? currentPlan.missing : [];
      if (missingIds.length) {
        const jobRes = await fetch('/api/models/install', {
          method: 'POST',
          headers: authHeaders(),
          body: JSON.stringify({ ids: missingIds }),
        });
        if (jobRes.ok) {
          const job = await jobRes.json();
          for (let attempt = 0; attempt < 20; attempt++) {
            await new Promise((r) => setTimeout(r, 250));
            const poll = await fetch(`/api/jobs/${encodeURIComponent(job.job_id)}`, { headers: authHeaders() });
            if (!poll.ok) break;
            const state = await poll.json();
            $('installProgressFill').style.width = `${Math.round((state.progress || 0.5) * 100)}%`;
            if (state.state === 'done') break;
          }
        }
      }

      $('installProgressFill').style.width = '85%';
      const routeRes = await fetch('/api/route', {
        method: 'POST',
        headers: authHeaders(),
        body: JSON.stringify({
          src,
          tgt,
          goal,
          provider,
          strategy,
          stt: currentPlan?.stt?.id,
          mt: currentPlan?.mt?.id,
          tts: currentPlan?.tts?.id,
          voice_clone: goal === 'voice_clone',
        }),
      });
      if (!routeRes.ok) throw new Error(`Route sync failed (${routeRes.status})`);

      const cfgRes = await fetch('/api/config', {
        method: 'PATCH',
        headers: authHeaders(),
        body: JSON.stringify({
          goal,
          voice_clone: goal === 'voice_clone',
          route: { source_lang: src, target_lang: tgt, strategy },
          pipeline: { default_strategy: strategy },
          provider: { active_provider: provider, stt_provider: provider, mt_provider: provider },
        }),
      });
      if (!cfgRes.ok) throw new Error(`Config update failed (${cfgRes.status})`);

      $('installProgressFill').style.width = '100%';
      await runSelfTest();
      await refreshCatalogAndProviders();
    } catch (err) {
      $('routeInstallStatus').textContent = `Route preparation failed: ${err.message}`;
      $('routeInstallStatus').className = 'hint status-bad';
    } finally {
      $('prepareRouteBtn').disabled = false;
    }
  });

  $('selftestBtn').addEventListener('click', runSelfTest);

  async function enumerateSinks() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
      $('cableCheckStatus').textContent = 'Browser media device enumeration is unavailable in this context.';
      return;
    }
    const devices = await navigator.mediaDevices.enumerateDevices();
    const outputs = devices.filter((d) => d.kind === 'audiooutput');
    const select = $('setupOutputSelect');
    const savedSink = localStorage.getItem('preferredAudioOutput') || '';
    select.replaceChildren(new Option('Speakers / headphones (default)', ''));

    let virtualFound = '';
    outputs.forEach((d, idx) => {
      const opt = new Option(d.label || `Audio Output ${idx + 1}`, d.deviceId);
      if (savedSink && d.deviceId === savedSink) opt.selected = true;
      select.appendChild(opt);
      if (/blackhole|vb-cable|vb cable|vb-audio|null|bp_virtual/i.test(d.label || '')) {
        virtualFound = d.label;
      }
    });

    if (virtualFound) {
      $('cableDetectBadge').textContent = 'Virtual cable detected';
      $('cableCheckStatus').textContent = `Found virtual sink: ${virtualFound}. Select it above and send the test tone.`;
      $('cableCheckStatus').className = 'hint status-ok';
    } else if (outputs.length && outputs.every((d) => !d.label)) {
      $('cableCheckStatus').textContent = 'Click "Detect devices & 16 kHz resampler" to unlock audio labels.';
    }
  }

  $('unlockAudioBtn').addEventListener('click', async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: 'interactive' });
      const rate = ctx.sampleRate;
      await ctx.audioWorklet.addModule('/ui/live-speech/audio-processor.js');
      await ctx.close().catch(() => {});
      stream.getTracks().forEach((t) => t.stop());
      await enumerateSinks();
      $('cableDetectBadge').textContent = `${rate}→16k Hz OK`;
      $('cableCheckStatus').textContent = `Microphone unlocked (${rate} Hz hardware rate → anti-aliased 16000 Hz PCM ready).`;
      $('cableCheckStatus').className = 'hint status-ok';
    } catch (err) {
      $('cableCheckStatus').textContent = `Device check failed: ${err.message}`;
      $('cableCheckStatus').className = 'hint status-bad';
    }
  });

  function buildChimeWavBlob() {
    const sr = 16000;
    const len = Math.floor(sr * 0.45);
    const buf = new ArrayBuffer(44 + len * 2);
    const dv = new DataView(buf);
    const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i)); };
    writeStr(0, 'RIFF'); dv.setUint32(4, 36 + len * 2, true); writeStr(8, 'WAVE');
    writeStr(12, 'fmt '); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
    dv.setUint32(24, sr, true); dv.setUint32(28, sr * 2, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
    writeStr(36, 'data'); dv.setUint32(40, len * 2, true);
    for (let i = 0; i < len; i++) {
      const t = i / sr;
      const freq = t < 0.22 ? 440 : 659.25;
      const env = Math.min(1, i / 400) * Math.min(1, (len - i) / 600);
      const sample = Math.sin(2 * Math.PI * freq * t) * env * 0.22;
      dv.setInt16(44 + i * 2, Math.round(sample * 32767), true);
    }
    return new Blob([buf], { type: 'audio/wav' });
  }

  $('testCableBtn').addEventListener('click', async () => {
    const sinkId = $('setupOutputSelect').value;
    if (sinkId) localStorage.setItem('preferredAudioOutput', sinkId);
    else localStorage.removeItem('preferredAudioOutput');

    const url = URL.createObjectURL(buildChimeWavBlob());
    const audio = new Audio(url);
    try {
      if (sinkId) {
        if (typeof audio.setSinkId !== 'function') {
          throw new Error('Browser does not support setSinkId output routing (use Chrome or Edge).');
        }
        await audio.setSinkId(sinkId);
      }
      await audio.play();
      cableTested = true;
      const sinkLabel = $('setupOutputSelect').selectedOptions[0]?.textContent || 'Default output';
      $('cableCheckStatus').textContent = `Test chime sent cleanly to: ${sinkLabel}.`;
      $('cableCheckStatus').className = 'hint status-ok';
    } catch (err) {
      $('cableCheckStatus').textContent = `Output routing check failed: ${err.message}`;
      $('cableCheckStatus').className = 'hint status-bad';
    } finally {
      audio.onended = () => URL.revokeObjectURL(url);
    }
  });

  $('completeSetupBtn').addEventListener('click', async () => {
    const src = $('setupSrcLang').value;
    const tgt = $('setupTgtLang').value;
    const goal = $('setupGoal').value;
    const provider = $('setupProvider').value;
    const sinkId = $('setupOutputSelect').value;

    if (sinkId) localStorage.setItem('preferredAudioOutput', sinkId);
    try {
      localStorage.setItem('bp.langPair', JSON.stringify({ src, tgt }));
    } catch {
      // ignore
    }

    window.BPSetupState.writeCalibration({
      envSignature: window.BPSetupState.computeEnvSignature(detectedHardware),
      src,
      tgt,
      goal,
      provider,
      sinkId,
      routePrepared,
      cableTested,
    });

    window.location.href = `/ui/live-speech/live.html?from=${encodeURIComponent(src)}&to=${encodeURIComponent(tgt)}`;
  });

  $('resetCalibrationBtn').addEventListener('click', () => {
    window.BPSetupState.clearCalibration();
    updateCalibrationBanner();
  });

  ['profileSelect', 'setupSrcLang', 'setupTgtLang', 'setupGoal', 'setupProvider'].forEach((id) => {
    $(id).addEventListener('change', () => {
      loadHardwareAndPlan();
      refreshCatalogAndProviders();
    });
  });
  $('catalogSearch').addEventListener('input', refreshCatalogAndProviders);
  $('catalogStage').addEventListener('change', refreshCatalogAndProviders);

  function hydrateSavedSelections() {
    const saved = window.BPSetupState && window.BPSetupState.readCalibration ? window.BPSetupState.readCalibration() : null;
    if (!saved) return;
    const applyIfValid = (id, val) => {
      const el = $(id);
      if (el && val && [...el.options].some((o) => o.value === val)) el.value = val;
    };
    applyIfValid('setupSrcLang', saved.src);
    applyIfValid('setupTgtLang', saved.tgt);
    applyIfValid('setupGoal', saved.goal);
    applyIfValid('setupProvider', saved.provider);
  }

  hydrateSavedSelections();
  loadHardwareAndPlan();
  refreshCatalogAndProviders();
  enumerateSinks().catch(() => {});
});
