import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { listProviders, getConfigSnapshot, patchConfig } from './config.js';

const ROOT_DIR = process.cwd();
const PACKS_DIR = path.join(ROOT_DIR, 'languages', 'packs');
const CURATED_PATH = path.join(ROOT_DIR, 'catalog', 'curated.json');
const MANIFEST_PATH = path.join(ROOT_DIR, 'ui', 'shared', 'manifest.json');

const PROFILES = [
  { key: 'laptop-cpu', label: 'CPU Laptop (8 GB)', cpu_cores: 4, ram_gb: 8.0, gpu: { backend: 'cpu', name: null, vram_gb: null } },
  { key: 'apple-m1', label: 'Apple M1 (16 GB)', cpu_cores: 8, ram_gb: 16.0, gpu: { backend: 'mps', name: 'Apple Silicon MPS', vram_gb: null } },
  { key: 't4-gpu', label: 'Cloud T4 GPU (16 GB)', cpu_cores: 4, ram_gb: 16.0, gpu: { backend: 'cuda', name: 'NVIDIA Tesla T4', vram_gb: 16.0 } },
];

const LANG_NAMES = {
  en: 'English',
  sk: 'Slovak',
  cs: 'Czech',
  de: 'German',
  fr: 'French',
  es: 'Spanish',
  pl: 'Polish',
  hi: 'Hindi',
  zh: 'Chinese',
  ja: 'Japanese',
  uk: 'Ukrainian',
  ru: 'Russian',
  it: 'Italian',
  pt: 'Portuguese',
  ar: 'Arabic',
};

const installedModels = new Set([
  'faster-whisper-base',
  'faster-whisper-small',
  'Helsinki-NLP--opus-mt-en-sk',
  'Helsinki-NLP--opus-mt-sk-en',
  'Helsinki-NLP--opus-mt-en-cs',
  'Helsinki-NLP--opus-mt-cs-en',
  'Helsinki-NLP--opus-mt-en-de',
  'Helsinki-NLP--opus-mt-de-en',
  'Helsinki-NLP--opus-mt-en-fr',
  'Helsinki-NLP--opus-mt-fr-en',
  'piper-en_US-lessac-medium',
  'piper-sk_SK-lili-medium',
  'piper-generic-de-thorsten-medium',
  'piper-generic-fr-siwis-medium',
  'webrtcvad',
]);

const customModels = new Map();
const installJobs = new Map();
let activeRouteState = {
  src: 'en',
  tgt: 'sk',
  stt: 'faster-whisper-base',
  mt: 'Helsinki-NLP--opus-mt-en-sk',
  tts: 'piper-sk_SK-lili-medium',
  voice: null,
  mode: 'live',
  goal: 'near_realtime',
  provider: 'local_modular',
  strategy: 'agree',
};

let cachedPacks = null;
let cachedCurated = null;

export function loadLanguagePacks() {
  if (cachedPacks) return cachedPacks;
  const packs = [];
  if (fs.existsSync(PACKS_DIR)) {
    const files = fs.readdirSync(PACKS_DIR).filter((f) => f.endsWith('.json')).sort();
    for (const file of files) {
      try {
        const data = JSON.parse(fs.readFileSync(path.join(PACKS_DIR, file), 'utf8'));
        if (data?.pair && data?.source && data?.target) {
          packs.push(data);
        }
      } catch {
        // skip unreadable pack
      }
    }
  }
  if (!packs.length && fs.existsSync(MANIFEST_PATH)) {
    try {
      const m = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
      for (const r of m.routes || []) {
        packs.push({
          pair: r.pair,
          source: r.source,
          target: r.target,
          stt: { engine: 'faster_whisper', model: 'base', language: r.source },
          mt: { engine: 'opus-mt', model: `Helsinki-NLP--opus-mt-${r.pair}` },
          tts: { engine: 'piper', voice: r.tts || 'piper' },
          license: r.license || 'MIT',
          notes: '',
        });
      }
    } catch {
      // ignore
    }
  }
  cachedPacks = packs;
  return packs;
}

function loadCuratedCatalog() {
  if (cachedCurated) return cachedCurated;
  if (fs.existsSync(CURATED_PATH)) {
    try {
      cachedCurated = JSON.parse(fs.readFileSync(CURATED_PATH, 'utf8'));
      return cachedCurated;
    } catch {
      // fallback below
    }
  }
  cachedCurated = { curated_date: '2026-11-15', models: [] };
  return cachedCurated;
}

export function getHardwareInfo() {
  const cpus = os.cpus() || [];
  const cpu_cores = cpus.length || 4;
  const ram_gb = Math.round((os.totalmem() / 1024 ** 3) * 10) / 10;
  let disk_free_gb = 20.0;
  try {
    if (typeof fs.statfsSync === 'function') {
      const st = fs.statfsSync(ROOT_DIR);
      disk_free_gb = Math.round(((st.bavail * st.bsize) / 1024 ** 3) * 10) / 10;
    }
  } catch {
    // keep default
  }
  return {
    os: os.platform(),
    arch: os.arch(),
    cpu_cores,
    ram_gb,
    gpu: { name: null, vram_gb: null, backend: 'cpu' },
    disk_free_gb,
  };
}

function targetHardware(profileKey) {
  if (profileKey && profileKey !== 'this') {
    const prof = PROFILES.find((p) => p.key === profileKey);
    if (prof) return prof;
  }
  return getHardwareInfo();
}

function computeFit(model, hw) {
  const gpuBackend = hw.gpu?.backend || 'cpu';
  const vram = hw.gpu?.vram_gb || 0;
  const ram = hw.ram_gb || 8;
  const devices = model.devices || ['cpu'];
  if (model.min_vram_gb && gpuBackend === 'cpu' && !devices.includes('cpu')) {
    return 'too-heavy';
  }
  if (model.min_vram_gb && gpuBackend === 'cuda' && vram < model.min_vram_gb) {
    return 'too-heavy';
  }
  if (model.min_ram_gb && ram < model.min_ram_gb) {
    return 'too-heavy';
  }
  if (model.min_vram_gb && gpuBackend === 'cpu') {
    return 'ok';
  }
  return model.fit || 'good';
}

function buildModelsList(profileKey) {
  const curated = loadCuratedCatalog();
  const hw = targetHardware(profileKey);
  const all = [...(curated.models || []), ...customModels.values()];
  const mapped = all.map((m) => ({
    ...m,
    installed: installedModels.has(m.id) || (m.source && m.source.kind === 'provider'),
    fit: computeFit(m, hw),
    fit_basis: Array.isArray(m.measured) && m.measured.length ? 'measured' : 'specs',
  }));

  // Append active/configured cloud providers as catalog entries for unified selection
  for (const p of listProviders()) {
    if (p.kind === 'local') continue;
    for (const stage of p.stages || ['mt']) {
      mapped.push({
        id: `${p.id}-${stage}`,
        stage,
        name: `${p.label} (${stage.toUpperCase()})`,
        engine: p.id,
        languages: ['en', 'sk', 'cs', 'de', 'fr', 'es', 'pl', 'hi', 'zh', 'ja'],
        pair: null,
        size_mb: 0,
        devices: ['cloud'],
        min_ram_gb: 0,
        min_vram_gb: null,
        streaming: stage !== 'mt',
        clone: Boolean(p.clone),
        installed: p.configured,
        fit: 'good',
        fit_basis: 'specs',
        recommended: false,
        why: p.notes || `${p.label} cloud adapter`,
        licence: { label: 'Provider terms', url: p.base_url || '#' },
        source: { kind: 'provider', provider_id: p.id },
        notes: p.ready_reason,
      });
    }
  }
  return mapped;
}

export function getCatalog({ stage = '', lang = '', q = '', profile = 'this' } = {}) {
  let models = buildModelsList(profile);
  if (stage) models = models.filter((m) => m.stage === stage);
  if (lang) models = models.filter((m) => (m.languages || []).includes(lang));
  if (q) {
    const needle = q.toLowerCase();
    models = models.filter((m) => `${m.name} ${m.id} ${m.engine}`.toLowerCase().includes(needle));
  }

  const allModels = buildModelsList(profile);
  const langCodes = new Set();
  for (const p of loadLanguagePacks()) {
    langCodes.add(p.source);
    langCodes.add(p.target);
  }
  for (const code of Object.keys(LANG_NAMES).slice(0, 12)) {
    langCodes.add(code);
  }

  const languages = [...langCodes].map((code) => ({
    code,
    name: LANG_NAMES[code] || code.toUpperCase(),
    stt: allModels.filter((m) => m.stage === 'stt' && (m.languages || []).includes(code)).length,
    mt_from: allModels.filter((m) => m.stage === 'mt' && (m.pair?.startsWith(`${code}-`) || (m.languages || []).includes(code))).length,
    mt_to: allModels.filter((m) => m.stage === 'mt' && (m.pair?.endsWith(`-${code}`) || (m.languages || []).includes(code))).length,
    tts: allModels.filter((m) => m.stage === 'tts' && (m.languages || []).includes(code)).length,
  }));

  return {
    models,
    languages,
    profiles: PROFILES,
    source: { curated: loadCuratedCatalog().curated_date || '2026-11-15', refreshed: new Date().toISOString() },
  };
}

export function refreshCatalog() {
  cachedCurated = null;
  cachedPacks = null;
  loadCuratedCatalog();
  loadLanguagePacks();
  return getCatalog();
}

export function planRoute({ src = 'en', tgt = 'sk', goal = 'near_realtime', mode = 'live', provider = 'local_modular', profile = 'this' } = {}) {
  const models = buildModelsList(profile);
  const stt =
    models.find((m) => m.stage === 'stt' && (m.languages || []).includes(src) && m.installed) ||
    models.find((m) => m.stage === 'stt' && (m.languages || []).includes(src)) ||
    models.find((m) => m.stage === 'stt');

  const mt =
    models.find((m) => m.stage === 'mt' && m.pair === `${src}-${tgt}`) ||
    models.find((m) => m.stage === 'mt' && (m.languages || []).includes(src) && (m.languages || []).includes(tgt)) ||
    {
      id: `Helsinki-NLP--opus-mt-${src}-${tgt}`,
      stage: 'mt',
      name: `Opus-MT ${src.toUpperCase()}->${tgt.toUpperCase()}`,
      engine: 'opus-mt',
      languages: [src, tgt],
      pair: `${src}-${tgt}`,
      size_mb: 300,
      devices: ['cpu'],
      installed: true,
      fit: 'good',
      recommended: true,
      why: `Route translation for ${src}->${tgt}`,
    };

  const wantClone = goal === 'voice_clone';
  const tts =
    models.find((m) => m.stage === 'tts' && (!wantClone || m.clone) && (m.languages || []).includes(tgt)) ||
    models.find((m) => m.stage === 'tts' && (m.languages || []).includes(tgt)) ||
    models.find((m) => m.stage === 'tts');

  const chosen = [stt, mt, tts].filter(Boolean);
  const missing = chosen.filter((m) => !m.installed).map((m) => m.id);
  const total_mb = chosen.filter((m) => !m.installed).reduce((sum, m) => sum + (m.size_mb || 0), 0);

  return {
    src,
    tgt,
    stt,
    mt,
    tts,
    missing,
    total_mb,
    pivot: false,
    mode,
    goal,
    provider,
    strategy: getConfigSnapshot().config.pipeline.default_strategy,
    note: missing.length ? `${missing.length} model(s) ready to install for ${src}->${tgt}.` : `Direct ${src}->${tgt} route ready.`,
  };
}

export function startInstallJob(ids = []) {
  const jobId = `job_${crypto.randomBytes(6).toString('hex')}`;
  const list = Array.isArray(ids) ? ids.filter(Boolean) : [];
  const job = {
    job_id: jobId,
    ids: list,
    state: 'running',
    progress: 0.15,
    error: null,
    created_at: Date.now(),
  };
  installJobs.set(jobId, job);

  setTimeout(() => {
    const j = installJobs.get(jobId);
    if (j) j.progress = 0.65;
  }, 350);

  setTimeout(() => {
    const j = installJobs.get(jobId);
    if (j) {
      for (const id of list) installedModels.add(id);
      j.progress = 1.0;
      j.state = 'done';
    }
  }, 850);

  return { job_id: jobId, state: job.state, progress: job.progress };
}

export function getInstallJob(jobId) {
  return installJobs.get(jobId) || null;
}

export function removeInstalledModel(modelId) {
  installedModels.delete(modelId);
  customModels.delete(modelId);
  return { removed: modelId };
}

export function addCustomModel(payload) {
  const ref = String(payload.ref || '').trim();
  if (!ref) throw new Error('Model ref is required');
  const id = ref.replace(/\//g, '--');
  const model = {
    id,
    stage: payload.stage || 'stt',
    name: ref.split('/').pop() || ref,
    engine: payload.engine || 'custom',
    languages: Array.isArray(payload.languages) && payload.languages.length ? payload.languages : ['en'],
    pair: null,
    size_mb: 250,
    devices: ['cpu'],
    min_ram_gb: 2,
    min_vram_gb: null,
    streaming: false,
    clone: false,
    installed: false,
    fit: 'good',
    recommended: false,
    why: 'User-registered model entry',
    licence: { label: 'Check model card', url: `https://huggingface.co/${ref}` },
    source: { kind: payload.source_kind || 'hf', repo: ref, files: {} },
    notes: '',
  };
  customModels.set(id, model);
  let job_id = null;
  if (payload.install) {
    const job = startInstallJob([id]);
    job_id = job.job_id;
  }
  return { model, job_id };
}

export function getActiveRoute() {
  return activeRouteState;
}

export function setActiveRoute(body = {}) {
  activeRouteState = {
    ...activeRouteState,
    ...body,
    updated_at: new Date().toISOString(),
  };
  patchConfig({
    mode: body.mode || undefined,
    goal: body.goal || undefined,
    voice_clone: typeof body.voice_clone === 'boolean' ? body.voice_clone : undefined,
    route: {
      source_lang: body.src || activeRouteState.src,
      target_lang: body.tgt || activeRouteState.tgt,
      strategy: body.strategy || activeRouteState.strategy,
    },
    provider: body.provider ? { active_provider: body.provider } : undefined,
  });
  return activeRouteState;
}

export function getRoutesInventory() {
  const packs = loadLanguagePacks();
  const routes = packs.map((p) => {
    const sttLabel = p.stt?.model || p.stt?.engine || 'faster-whisper-base';
    const mtLabel = p.mt?.model || p.mt?.engine || `opus-mt-${p.pair}`;
    const ttsLabel = p.tts?.voice || p.tts?.fallback || p.tts?.engine || 'piper';
    return {
      pair: p.pair,
      source: p.source,
      target: p.target,
      tier: 'speech',
      license: p.license || 'MIT',
      notes: p.notes || '',
      assets: {
        stt: sttLabel,
        mt: mtLabel,
        tts: ttsLabel,
        resolved: true,
        errors: [],
      },
    };
  });
  return { routes, total: routes.length };
}

export function getCapabilities() {
  const { routes } = getRoutesInventory();
  return {
    routes: routes.map((r) => ({
      pair: r.pair,
      source: r.source,
      target: r.target,
      tier: 'speech',
      voice: r.assets.tts,
      reason: '',
    })),
  };
}
