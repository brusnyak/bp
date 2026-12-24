const BUILTIN_PROVIDERS = [
  {
    id: 'local_modular',
    label: 'Local Modular (Open Weights)',
    kind: 'local',
    stages: ['stt', 'mt', 'tts'],
    env_var: null,
    base_url: null,
    default_model: 'faster-whisper + opus-mt + piper',
    clone: false,
    notes: 'In-process runtime pipeline with VAD segmentation and low-latency local routing.',
    builtin: true,
  },
  {
    id: 'gemini',
    label: 'Google Gemini API',
    kind: 'gemini',
    stages: ['stt', 'mt'],
    env_var: 'GEMINI_API_KEY',
    base_url: 'https://generativelanguage.googleapis.com/v1beta',
    default_model: 'gemini-2.5-flash',
    clone: false,
    notes: 'Multimodal audio transcription and translation via Gemini REST API.',
    builtin: true,
  },
  {
    id: 'nvidia',
    label: 'NVIDIA NIM',
    kind: 'nvidia',
    stages: ['stt', 'mt'],
    env_var: 'NVIDIA_API_KEY',
    base_url: 'https://integrate.api.nvidia.com/v1',
    default_model: 'nvidia/parakeet-tdt-0.6b-v2',
    clone: false,
    notes: 'Hosted NVIDIA NIM inference endpoint.',
    builtin: true,
  },
  {
    id: 'openrouter',
    label: 'OpenRouter API',
    kind: 'openrouter',
    stages: ['stt', 'mt', 'tts'],
    env_var: 'OPENROUTER_API_KEY',
    base_url: 'https://openrouter.ai/api/v1',
    default_model: 'google/gemini-2.5-flash',
    clone: false,
    notes: 'Unified OpenAI-compatible router across hosted models.',
    builtin: true,
  },
  {
    id: 'openai_compatible',
    label: 'OpenAI / Sidecar (vLLM / Ollama)',
    kind: 'openai_compatible',
    stages: ['stt', 'mt', 'tts'],
    env_var: 'OPENAI_API_KEY',
    base_url: process.env.OPENAI_BASE_URL || 'https://api.openai.com/v1',
    default_model: 'gpt-4o-mini',
    clone: false,
    notes: 'OpenAI API or compatible local sidecar (vLLM / Ollama / llama.cpp).',
    builtin: true,
  },
  {
    id: 'fish_speech',
    label: 'Fish Audio / Fish Speech',
    kind: 'fish_speech',
    stages: ['tts'],
    env_var: 'FISH_API_KEY',
    base_url: process.env.FISH_BASE_URL || 'https://api.fish.audio/v1',
    default_model: 'speech-1.6',
    clone: true,
    notes: 'Cloud or self-hosted Fish Speech zero-shot voice cloning.',
    builtin: true,
  },
];

export const PRESETS = [
  {
    id: 'local_near_realtime',
    label: 'Local · Near real-time',
    description: 'Low-latency local pipeline with fast VAD pause gating (0.45s).',
    patch: {
      mode: 'live',
      goal: 'near_realtime',
      voice_clone: false,
      pipeline: { default_strategy: 'agree', incremental: true },
      vad: { enabled: true, speech_rms_threshold: 0.012, silence_timeout_ms: 450, max_segment_ms: 2800 },
      engines: { stt_engine: 'faster_whisper', stt_model: 'base', mt_engine: 'opus-mt', tts_engine: 'piper' },
      provider: { active_provider: 'local_modular', stt_provider: 'local_modular', mt_provider: 'local_modular', tts_provider: 'local_modular', fallback_to_local: true },
    },
  },
  {
    id: 'local_high_accuracy',
    label: 'Local · Higher accuracy',
    description: 'Wait for fuller phrases before translating for fewer mid-sentence edits.',
    patch: {
      mode: 'live',
      goal: 'accuracy',
      voice_clone: false,
      pipeline: { default_strategy: 'wait_pause', incremental: false },
      vad: { enabled: true, speech_rms_threshold: 0.014, silence_timeout_ms: 700, max_segment_ms: 4500 },
      engines: { stt_engine: 'parakeet', stt_model: 'parakeet-tdt-0.6b-v3', mt_engine: 'opus-mt', tts_engine: 'piper' },
      provider: { active_provider: 'local_modular', stt_provider: 'local_modular', mt_provider: 'local_modular', tts_provider: 'local_modular', fallback_to_local: true },
    },
  },
  {
    id: 'local_voice_clone',
    label: 'Voice clone',
    description: 'Enable zero-shot voice cloning engines with saved speaker references.',
    patch: {
      mode: 'live',
      goal: 'voice_clone',
      voice_clone: true,
      engines: { tts_engine: 'omnivoice' },
    },
  },
  {
    id: 'api_gemini',
    label: 'API · Gemini Flash',
    description: 'Use Gemini API when GEMINI_API_KEY is configured, with local fallback.',
    patch: {
      mode: 'live',
      goal: 'api_first',
      voice_clone: false,
      provider: { active_provider: 'gemini', stt_provider: 'gemini', mt_provider: 'gemini', tts_provider: 'local_modular', fallback_to_local: true },
    },
  },
  {
    id: 'api_openrouter',
    label: 'API · OpenRouter',
    description: 'Route STT/MT via OpenRouter when OPENROUTER_API_KEY is set.',
    patch: {
      mode: 'live',
      goal: 'api_first',
      voice_clone: false,
      provider: { active_provider: 'openrouter', stt_provider: 'openrouter', mt_provider: 'openrouter', tts_provider: 'local_modular', fallback_to_local: true },
    },
  },
];

function buildDefaultConfig() {
  return {
    mode: 'live',
    goal: 'near_realtime',
    voice_clone: false,
    route: {
      source_lang: 'en',
      target_lang: 'sk',
      strategy: process.env.BP_DEFAULT_STRATEGY || 'agree',
    },
    pipeline: {
      default_strategy: process.env.BP_DEFAULT_STRATEGY || 'agree',
      prosody: process.env.BP_PROSODY !== '0',
      pace_sync: process.env.BP_PACE_SYNC !== '0',
      zonos_safe_rate_max: 1.25,
      incremental: process.env.BP_INCREMENTAL !== '0',
      incr_step_s: Number(process.env.BP_INCR_STEP_S) || 0.35,
      incr_max_wait_s: Number(process.env.BP_INCR_MAX_WAIT_S) || 0.8,
    },
    duplex: {
      mode: process.env.BP_DUPLEX_MODE || 'headphones',
      duck_gain: 0.1,
      barge_in_rms: 0.055,
    },
    vad: {
      enabled: true,
      aggressiveness: 3,
      speech_rms_threshold: 0.012,
      silence_timeout_ms: 450,
      max_segment_ms: 2800,
    },
    engines: {
      stt_engine: process.env.BP_STT_ENGINE || 'faster_whisper',
      stt_model: process.env.BP_STT_MODEL || 'base',
      mt_engine: process.env.BP_MT_ENGINE || 'opus-mt',
      tts_engine: process.env.BP_TTS_ENGINE || 'piper',
    },
    provider: {
      active_provider: process.env.BP_PROVIDER || 'local_modular',
      stt_provider: process.env.BP_PROVIDER || 'local_modular',
      mt_provider: process.env.BP_PROVIDER || 'local_modular',
      tts_provider: 'local_modular',
      fallback_to_local: process.env.BP_FALLBACK_TO_LOCAL !== '0',
    },
    rooms: {
      room_label: process.env.BP_ROOM_LABEL || 'Hybrid Room',
      max_speakers: 12,
      max_listeners: 120,
      tts_per_lang: process.env.BP_ROOM_TTS_PER_LANG !== '0',
    },
  };
}

let runtimeConfig = buildDefaultConfig();
const customProviders = new Map();

function enrichProvider(p) {
  if (p.kind === 'local') {
    return { ...p, configured: true, ready_reason: 'Ready locally' };
  }
  const hasKey = p.env_var ? Boolean((process.env[p.env_var] || '').trim()) : Boolean(p.base_url);
  return {
    ...p,
    configured: hasKey,
    ready_reason: hasKey ? `Configured (${p.env_var || 'URL'})` : `Set ${p.env_var || 'credentials'} in environment`,
  };
}

export function listProviders() {
  return [...BUILTIN_PROVIDERS, ...customProviders.values()].map(enrichProvider);
}

export function getProvider(id) {
  return listProviders().find((p) => p.id === id) || null;
}

export function addCustomProvider(payload) {
  const id = String(payload.id || '').trim().toLowerCase().replace(/[^a-z0-9_-]/g, '_');
  if (!id) throw new Error('Provider ID is required');
  if (BUILTIN_PROVIDERS.some((p) => p.id === id)) {
    throw new Error(`Cannot overwrite built-in provider "${id}"`);
  }
  const baseUrl = payload.base_url ? String(payload.base_url).trim() : null;
  if (baseUrl) {
    try {
      const parsed = new URL(baseUrl);
      if (!['http:', 'https:'].includes(parsed.protocol)) {
        throw new Error('Only http/https URLs allowed');
      }
    } catch {
      throw new Error('Invalid base_url');
    }
  }
  const entry = {
    id,
    label: String(payload.label || id).trim(),
    kind: String(payload.kind || 'openai_compatible').trim(),
    stages: Array.isArray(payload.stages) && payload.stages.length ? payload.stages : ['mt'],
    env_var: payload.env_var ? String(payload.env_var).trim() : null,
    base_url: baseUrl,
    default_model: String(payload.default_model || 'default').trim(),
    clone: Boolean(payload.clone),
    notes: 'Custom provider adapter',
    builtin: false,
  };
  customProviders.set(id, entry);
  return enrichProvider(entry);
}

export function removeCustomProvider(id) {
  if (!customProviders.has(id)) {
    throw new Error(`Custom provider "${id}" not found`);
  }
  customProviders.delete(id);
  if (runtimeConfig.provider.active_provider === id) {
    runtimeConfig.provider.active_provider = 'local_modular';
  }
  return listProviders();
}

export async function testProviderConnection(id) {
  const p = getProvider(id);
  if (!p) throw new Error(`Unknown provider "${id}"`);
  if (p.kind === 'local') {
    return { id: p.id, reachable: true, ready_reason: 'Ready locally', probe_detail: 'In-process' };
  }
  if (!p.configured) {
    return {
      id: p.id,
      reachable: false,
      ready_reason: p.ready_reason,
      probe_detail: `Missing ${p.env_var || 'configuration'}`,
    };
  }
  if (!p.base_url) {
    return { id: p.id, reachable: true, ready_reason: p.ready_reason, probe_detail: 'Key present' };
  }
  const headers = {};
  const key = p.env_var ? (process.env[p.env_var] || '').trim() : '';
  let probeUrl = p.base_url.replace(/\/$/, '');
  if (p.kind === 'gemini') {
    probeUrl = `${probeUrl}/models?key=${encodeURIComponent(key)}`;
  } else {
    probeUrl = `${probeUrl}/models`;
    if (key) headers.Authorization = `Bearer ${key}`;
  }
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    const resp = await fetch(probeUrl, { method: 'GET', headers, signal: controller.signal });
    clearTimeout(timer);
    if (resp.ok) {
      return { id: p.id, reachable: true, ready_reason: 'Connected', probe_detail: `HTTP ${resp.status}` };
    }
    return { id: p.id, reachable: false, ready_reason: `HTTP ${resp.status}`, probe_detail: `HTTP ${resp.status}` };
  } catch (err) {
    return { id: p.id, reachable: false, ready_reason: 'Unreachable', probe_detail: err.message };
  }
}

function deepMerge(target, patch) {
  const out = { ...target };
  for (const [k, v] of Object.entries(patch || {})) {
    if (v && typeof v === 'object' && !Array.isArray(v) && out[k] && typeof out[k] === 'object') {
      out[k] = deepMerge(out[k], v);
    } else if (v !== undefined) {
      out[k] = v;
    }
  }
  return out;
}

export function getConfigSnapshot() {
  return {
    config: runtimeConfig,
    providers: listProviders(),
    presets: PRESETS.map(({ id, label, description }) => ({ id, label, description })),
  };
}

export function patchConfig(patch) {
  const errors = [];
  if (patch?.vad) {
    const { speech_rms_threshold, silence_timeout_ms, max_segment_ms } = patch.vad;
    if (speech_rms_threshold !== undefined && (Number.isNaN(Number(speech_rms_threshold)) || speech_rms_threshold < 0.001 || speech_rms_threshold > 0.5)) {
      errors.push({ path: 'vad.speech_rms_threshold', message: 'Must be between 0.001 and 0.5' });
    }
    if (silence_timeout_ms !== undefined && (Number.isNaN(Number(silence_timeout_ms)) || silence_timeout_ms < 100 || silence_timeout_ms > 5000)) {
      errors.push({ path: 'vad.silence_timeout_ms', message: 'Must be between 100 and 5000 ms' });
    }
    if (max_segment_ms !== undefined && (Number.isNaN(Number(max_segment_ms)) || max_segment_ms < 500 || max_segment_ms > 30000)) {
      errors.push({ path: 'vad.max_segment_ms', message: 'Must be between 500 and 30000 ms' });
    }
  }
  if (errors.length) {
    const err = new Error('Invalid configuration');
    err.errors = errors;
    throw err;
  }
  runtimeConfig = deepMerge(runtimeConfig, patch);
  return getConfigSnapshot();
}

export function resetConfig() {
  runtimeConfig = buildDefaultConfig();
  return getConfigSnapshot();
}

export function applyPreset(presetId) {
  const preset = PRESETS.find((p) => p.id === presetId);
  if (!preset) {
    throw new Error(`Unknown preset "${presetId}"`);
  }
  runtimeConfig = deepMerge(runtimeConfig, preset.patch);
  return getConfigSnapshot();
}

export function getSessionConfig() {
  return {
    default_strategy: runtimeConfig.pipeline.default_strategy,
    prosody: runtimeConfig.pipeline.prosody,
    incremental: runtimeConfig.pipeline.incremental,
    vad: runtimeConfig.vad,
    engines: runtimeConfig.engines,
    provider: runtimeConfig.provider,
  };
}
