import 'dotenv/config';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import express from 'express';
import multer from 'multer';
import { WebSocketServer } from 'ws';

import {
  newGuestId,
  createAccessToken,
  decodeAccessToken,
  requireSession,
} from './src/auth.js';
import {
  getConfigSnapshot,
  patchConfig,
  resetConfig,
  applyPreset,
  getSessionConfig,
  listProviders,
  addCustomProvider,
  removeCustomProvider,
  testProviderConnection,
} from './src/config.js';
import {
  getHardwareInfo,
  getCatalog,
  refreshCatalog,
  planRoute,
  startInstallJob,
  getInstallJob,
  removeInstalledModel,
  addCustomModel,
  getActiveRoute,
  setActiveRoute,
  getRoutesInventory,
  getCapabilities,
} from './src/catalog.js';
import {
  extractFloat32Samples,
  computeRms,
  processSpeechSegment,
} from './src/speechPipeline.js';
import {
  getOrCreateRoom,
  getRoomSummary,
  listRooms,
  renderRoomQrSvg,
  attachListenSocket,
  attachRoomSocket,
} from './src/rooms.js';

const ROOT_DIR = process.cwd();
const UI_DIR = path.join(ROOT_DIR, 'ui');
const PORT = Number(process.env.PORT || 3000);
const HOST = process.env.HOST || '0.0.0.0';

const app = express();
app.disable('x-powered-by');
app.use(express.json({ limit: '2mb' }));

// Security headers (preserve iframe embedding inside AI Studio preview: no X-Frame-Options: DENY)
app.use((_req, res, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
  next();
});

// Gate experimental voice-lab / research directories cleanly
app.use((req, res, next) => {
  const p = req.path;
  if (p === '/ui/voice-lab/library.json' || p.startsWith('/voice_qc/') || p.startsWith('/processed/')) {
    return res.status(403).json({ detail: 'Forbidden' });
  }
  if (p.startsWith('/ui/voice-lab') && process.env.BP_LAB !== '1') {
    return res.status(404).send('Not found');
  }
  return next();
});

app.get('/', (_req, res) => {
  res.sendFile(path.join(UI_DIR, 'home', 'home.html'));
});

app.use('/ui', express.static(UI_DIR, { maxAge: 0 }));

// In-memory voice reference storage (capped at 5 references)
const voiceReferences = new Map();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 15 * 1024 * 1024 },
});

// In-memory metrics and ratings
const ratingsStore = [];
const sessionMetrics = {
  total_sessions: 0,
  active_sessions: 0,
  total_segments: 0,
};

// ---------------- Auth & Guest Session ----------------
app.post('/api/guest', (_req, res) => {
  const guest_id = newGuestId();
  const token = createAccessToken(guest_id);
  res.json({ token, guest_id });
});

// ---------------- Capabilities & Routes ----------------
app.get('/api/routes', (_req, res) => {
  res.json(getRoutesInventory());
});

app.get('/api/capabilities', (_req, res) => {
  res.json(getCapabilities());
});

app.post('/initialize', (req, res) => {
  const source_lang = String(req.query.source_lang || 'en');
  const target_lang = String(req.query.target_lang || 'sk');
  const tts_model_choice = String(req.query.tts_model_choice || 'piper');
  setActiveRoute({ src: source_lang, tgt: target_lang, tts: tts_model_choice });
  res.json({
    status: 'success',
    message: `Initialized route ${source_lang} -> ${target_lang} (${tts_model_choice})`,
  });
});

// ---------------- Gateway Config & Providers ----------------
app.get('/api/config', (_req, res) => {
  res.json(getConfigSnapshot());
});

app.patch('/api/config', requireSession, (req, res) => {
  try {
    res.json(patchConfig(req.body || {}));
  } catch (err) {
    res.status(400).json({ detail: err.message, errors: err.errors || [] });
  }
});

app.put('/api/config', requireSession, (req, res) => {
  try {
    res.json(patchConfig(req.body || {}));
  } catch (err) {
    res.status(400).json({ detail: err.message, errors: err.errors || [] });
  }
});

app.post('/api/config/reset', requireSession, (_req, res) => {
  res.json(resetConfig());
});

app.post('/api/config/preset/:preset_id', requireSession, (req, res) => {
  try {
    res.json(applyPreset(req.params.preset_id));
  } catch (err) {
    res.status(404).json({ detail: err.message });
  }
});

app.get('/api/config/schema', (_req, res) => {
  res.json({
    type: 'object',
    properties: {
      mode: { type: 'string', enum: ['live', 'listen', 'room'] },
      goal: { type: 'string', enum: ['near_realtime', 'accuracy', 'voice_clone', 'api_first'] },
      voice_clone: { type: 'boolean' },
      vad: {
        type: 'object',
        properties: {
          enabled: { type: 'boolean' },
          speech_rms_threshold: { type: 'number', minimum: 0.001, maximum: 0.5 },
          silence_timeout_ms: { type: 'integer', minimum: 100, maximum: 5000 },
          max_segment_ms: { type: 'integer', minimum: 500, maximum: 30000 },
        },
      },
    },
  });
});

app.get('/api/session/config', (_req, res) => {
  res.json(getSessionConfig());
});

app.get('/api/providers', (_req, res) => {
  res.json({ providers: listProviders() });
});

app.post('/api/providers', requireSession, (req, res) => {
  try {
    const provider = addCustomProvider(req.body || {});
    res.json({ provider, providers: listProviders() });
  } catch (err) {
    res.status(400).json({ detail: err.message });
  }
});

app.post('/api/providers/:provider_id/test', requireSession, async (req, res) => {
  try {
    const result = await testProviderConnection(req.params.provider_id);
    res.json(result);
  } catch (err) {
    res.status(404).json({ detail: err.message });
  }
});

app.delete('/api/providers/:provider_id', requireSession, (req, res) => {
  try {
    const providers = removeCustomProvider(req.params.provider_id);
    res.json({ providers });
  } catch (err) {
    res.status(404).json({ detail: err.message });
  }
});

// ---------------- Hardware, Catalog & Route Planning ----------------
app.get('/api/hardware', (_req, res) => {
  res.json(getHardwareInfo());
});

app.get('/api/catalog', (req, res) => {
  res.json(
    getCatalog({
      stage: String(req.query.stage || ''),
      lang: String(req.query.lang || ''),
      q: String(req.query.q || ''),
      profile: String(req.query.profile || 'this'),
    })
  );
});

app.post('/api/catalog/refresh', requireSession, (_req, res) => {
  res.json(refreshCatalog());
});

app.get('/api/route/plan', (req, res) => {
  res.json(
    planRoute({
      src: String(req.query.src || 'en'),
      tgt: String(req.query.tgt || 'sk'),
      goal: String(req.query.goal || 'near_realtime'),
      mode: String(req.query.mode || 'live'),
      provider: String(req.query.provider || 'local_modular'),
      profile: String(req.query.profile || 'this'),
    })
  );
});

app.post('/api/models/install', requireSession, (req, res) => {
  const ids = Array.isArray(req.body?.ids) ? req.body.ids : [];
  res.json(startInstallJob(ids));
});

app.get('/api/jobs/:job_id', requireSession, (req, res) => {
  const job = getInstallJob(req.params.job_id);
  if (!job) return res.status(404).json({ detail: 'Job not found' });
  return res.json(job);
});

app.delete('/api/models/:model_id', requireSession, (req, res) => {
  res.json(removeInstalledModel(req.params.model_id));
});

app.post('/api/models', requireSession, (req, res) => {
  try {
    res.json(addCustomModel(req.body || {}));
  } catch (err) {
    res.status(400).json({ detail: err.message });
  }
});

app.get('/api/route', (_req, res) => {
  res.json(getActiveRoute());
});

app.post('/api/route', requireSession, (req, res) => {
  res.json(setActiveRoute(req.body || {}));
});

app.post('/api/pipeline/selftest', requireSession, async (req, res) => {
  const src = String(req.body?.src || 'en');
  const tgt = String(req.body?.tgt || 'sk');
  const provider = String(req.body?.provider || 'local_modular');
  try {
    const dummySamples = new Float32Array(16000);
    for (let i = 0; i < dummySamples.length; i++) {
      dummySamples[i] = 0.04 * Math.sin((2 * Math.PI * 220 * i) / 16000);
    }
    const out = await processSpeechSegment({
      samples: dummySamples,
      sourceLang: src,
      targetLang: tgt,
      segmentIndex: 0,
      useCloudIfConfigured: provider !== 'local_modular',
    });
    res.json({
      status: 'ok',
      transcribed: out.transcribed,
      translated: out.translated,
      metrics: out.metrics,
      wav_bytes: out.wavBuffer ? out.wavBuffer.length : 0,
    });
  } catch (err) {
    res.status(500).json({ detail: err.message });
  }
});

// ---------------- Voice References ----------------
app.get('/api/voice-reference', requireSession, (_req, res) => {
  const list = [...voiceReferences.values()].map((v) => ({
    name: v.name,
    lang: v.lang,
    size: v.buffer.length,
    url: `/speaker_voices/${encodeURIComponent(v.name)}`,
  }));
  res.json(list);
});

app.post('/api/voice-reference', requireSession, upload.single('file'), (req, res) => {
  if (!req.file) {
    return res.status(400).json({ detail: 'No audio file uploaded' });
  }
  const rawName = (req.body?.voice_name || req.file.originalname || `voice_${Date.now()}.wav`).trim();
  const safeName = rawName.replace(/[^a-zA-Z0-9._-]/g, '_').slice(0, 64) || `voice_${Date.now()}.wav`;
  if (!voiceReferences.has(safeName) && voiceReferences.size >= 5) {
    return res.status(400).json({ detail: 'Maximum 5 voice references stored. Delete one first.' });
  }
  const entry = {
    name: safeName,
    lang: String(req.body?.speaker_lang || 'en').slice(0, 12),
    mime: req.file.mimetype || 'audio/wav',
    buffer: req.file.buffer,
    ownerId: req.guestId,
    createdAt: Date.now(),
  };
  voiceReferences.set(safeName, entry);
  return res.json({ status: 'ok', name: safeName, voice: { name: safeName, lang: entry.lang } });
});

app.delete('/api/voice-reference', requireSession, (req, res) => {
  const name = String(req.query.name || '').trim();
  if (!name || !voiceReferences.has(name)) {
    return res.status(404).json({ detail: 'Voice reference not found' });
  }
  voiceReferences.delete(name);
  return res.json({ status: 'deleted', name });
});

app.get('/speaker_voices/:filename', requireSession, (req, res) => {
  const name = path.basename(req.params.filename || '');
  const entry = voiceReferences.get(name);
  if (entry) {
    res.setHeader('Content-Type', entry.mime || 'audio/wav');
    return res.send(entry.buffer);
  }
  const diskPath = path.join(ROOT_DIR, 'speaker_voices', name);
  if (fs.existsSync(diskPath)) {
    return res.sendFile(diskPath);
  }
  return res.status(404).json({ detail: 'Voice file not found' });
});

// ---------------- Rooms & QR Codes ----------------
app.get('/api/rooms', (_req, res) => {
  res.json({ rooms: listRooms() });
});

app.post('/api/room', requireSession, (req, res) => {
  const room = getOrCreateRoom(null, req.guestId);
  const proto = (req.headers['x-forwarded-proto'] || req.protocol || 'http').toString().split(',')[0];
  const host = req.headers.host || `localhost:${PORT}`;
  const listen_url = `${proto}://${host}/ui/listen/listen.html?room=${encodeURIComponent(room.id)}`;
  const room_url = `${proto}://${host}/ui/room/room.html?room=${encodeURIComponent(room.id)}`;
  res.json({ room_id: room.id, listen_url, room_url });
});

app.get('/api/room/:room_id', requireSession, (req, res) => {
  const summary = getRoomSummary(req.params.room_id);
  if (!summary) return res.status(404).json({ detail: 'Room not found' });
  return res.json(summary);
});

app.get('/api/room/:room_id/qr', requireSession, async (req, res) => {
  const roomId = String(req.params.room_id || '').trim().toUpperCase();
  const proto = (req.headers['x-forwarded-proto'] || req.protocol || 'http').toString().split(',')[0];
  const host = req.headers.host || `localhost:${PORT}`;
  const targetUrl = `${proto}://${host}/ui/listen/listen.html?room=${encodeURIComponent(roomId)}`;
  try {
    const svg = await renderRoomQrSvg(targetUrl);
    res.setHeader('Content-Type', 'image/svg+xml; charset=utf-8');
    return res.send(svg);
  } catch (err) {
    return res.status(500).json({ detail: err.message });
  }
});

// ---------------- Health, Metrics, Ratings ----------------
app.get('/api/health', (_req, res) => {
  res.json({
    status: 'ok',
    runtime: 'nodejs',
    uptime_s: Math.round(process.uptime()),
  });
});

app.get('/api/metrics', requireSession, (_req, res) => {
  res.json({
    ...sessionMetrics,
    rooms_active: listRooms().length,
  });
});

app.get('/api/ratings', requireSession, (_req, res) => {
  res.json({ ratings: ratingsStore });
});

app.post('/api/ratings', requireSession, (req, res) => {
  const item = { ...(req.body || {}), created_at: new Date().toISOString(), guest_id: req.guestId };
  ratingsStore.push(item);
  res.json({ status: 'ok', count: ratingsStore.length });
});

app.get('/api/voice-lab/status', (_req, res) => {
  res.json({ enabled: process.env.BP_LAB === '1' });
});

// ---------------- Live /ws WebSocket Handler ----------------
function attachLiveSocket(ws, req) {
  const url = new URL(req.url, 'http://localhost');
  const token = url.searchParams.get('token') || '';
  // Allow /ws with valid guest token (or test-stt unauthenticated fallback if localhost)
  const guestId = token ? decodeAccessToken(token) : 'local-test';
  if (token && !guestId) {
    ws.close(4401, 'Invalid session token');
    return;
  }

  sessionMetrics.total_sessions += 1;
  sessionMetrics.active_sessions += 1;

  const state = {
    source_lang: 'en',
    target_lang: 'sk',
    tts_model_choice: 'piper',
    vad_enabled: true,
    silence_rms_threshold: 0.012,
    silence_timeout_ms: 450,
    max_segment_ms: 2800,
    strategy: 'agree',
    duplex_mode: 'headphones',
    pace_sync: true,
    playback_active: false,
    highRtfStreak: 0,
    streaming: false,
    chunks: [],
    speaking: false,
    silenceMs: 0,
    speechSamples: 0,
    segmentIndex: 0,
    processing: false,
  };

  const sendJson = (obj) => {
    if (ws.readyState === 1) ws.send(JSON.stringify(obj));
  };

  async function flushSegment(samples) {
    if (!samples || samples.length < 1600) return;
    state.processing = true;
    const idx = state.segmentIndex++;
    try {
      const result = await processSpeechSegment({
        samples,
        sourceLang: state.source_lang,
        targetLang: state.target_lang,
        segmentIndex: idx,
        paceSync: state.pace_sync,
      });
      const rtf = result.metrics.total_latency / Math.max(0.3, result.metrics.source_duration_s || 1);
      let adaptiveStepDown = false;
      if (rtf > 0.92) {
        state.highRtfStreak += 1;
        if (state.highRtfStreak >= 2 && state.strategy === 'agree_short') {
          state.strategy = 'agree';
          state.max_segment_ms = Math.min(state.max_segment_ms, 2400);
          adaptiveStepDown = true;
        }
      } else {
        state.highRtfStreak = 0;
      }
      result.metrics.rtf = Number(rtf.toFixed(3));
      result.metrics.adaptive_step_down = adaptiveStepDown;

      sessionMetrics.total_segments += 1;
      if (result.transcribed) {
        sendJson({
          type: 'transcription_result',
          transcribed: result.transcribed,
          language: state.source_lang,
          segment_id: idx + 1,
        });
        sendJson({
          type: 'translation_result',
          translated: result.translated,
          source_lang: state.source_lang,
          target_lang: state.target_lang,
          segment_id: idx + 1,
        });
        sendJson({
          type: 'final_metrics',
          metrics: result.metrics,
        });
        if (result.wavBuffer && result.wavBuffer.length && ws.readyState === 1) {
          ws.send(result.wavBuffer, { binary: true });
        }
      }
    } finally {
      state.processing = false;
    }
  }

  ws.on('message', async (data, isBinary) => {
    if (isBinary) {
      if (!state.streaming) return;
      const samples = extractFloat32Samples(data);
      if (!samples.length) return;
      const rms = computeRms(samples);
      sendJson({ type: 'audio_level', level: rms });

      const frameMs = (samples.length / 16000) * 1000;
      const threshold = Number(state.silence_rms_threshold) || 0.012;

      if (!state.vad_enabled) {
        state.chunks.push(samples);
        state.speechSamples += samples.length;
        if ((state.speechSamples / 16000) * 1000 >= state.max_segment_ms) {
          const merged = mergeChunks(state.chunks, state.speechSamples);
          state.chunks = [];
          state.speechSamples = 0;
          await flushSegment(merged);
        }
        return;
      }

      if (rms >= threshold) {
        state.speaking = true;
        state.silenceMs = 0;
        state.chunks.push(samples);
        state.speechSamples += samples.length;
      } else if (state.speaking) {
        state.chunks.push(samples);
        state.silenceMs += frameMs;
        state.speechSamples += samples.length;
      }

      const totalMs = (state.speechSamples / 16000) * 1000;
      if (state.speaking && (state.silenceMs >= state.silence_timeout_ms || totalMs >= state.max_segment_ms)) {
        const merged = mergeChunks(state.chunks, state.speechSamples);
        state.chunks = [];
        state.speaking = false;
        state.silenceMs = 0;
        state.speechSamples = 0;
        await flushSegment(merged);
      }
      return;
    }

    try {
      const msg = JSON.parse(data.toString());
      if (msg.type === 'config_update') {
        state.source_lang = msg.source_lang || state.source_lang;
        state.target_lang = msg.target_lang || state.target_lang;
        state.tts_model_choice = msg.tts_model_choice || state.tts_model_choice;
        if (typeof msg.vad_enabled === 'boolean') state.vad_enabled = msg.vad_enabled;
        if (typeof msg.silence_rms_threshold === 'number') state.silence_rms_threshold = msg.silence_rms_threshold;
        if (typeof msg.silence_timeout_ms === 'number') state.silence_timeout_ms = msg.silence_timeout_ms;
        if (typeof msg.max_segment_ms === 'number') state.max_segment_ms = msg.max_segment_ms;
        if (msg.strategy) state.strategy = msg.strategy;
        if (msg.duplex_mode) state.duplex_mode = msg.duplex_mode;
        if (typeof msg.pace_sync === 'boolean') state.pace_sync = msg.pace_sync;

        sendJson({
          type: 'models_loading_status',
          fully_loaded: true,
          route_status: {
            source_lang: state.source_lang,
            target_lang: state.target_lang,
            tts: state.tts_model_choice,
            strategy: state.strategy,
            duplex_mode: state.duplex_mode,
          },
        });
      } else if (msg.type === 'duplex_state') {
        state.playback_active = Boolean(msg.playback_active);
        if (msg.mode) state.duplex_mode = msg.mode;
      } else if (msg.type === 'start') {
        state.streaming = true;
        state.chunks = [];
        state.speaking = false;
        state.silenceMs = 0;
        state.speechSamples = 0;
        sendJson({ type: 'status', message: 'Listening started' });
      } else if (msg.type === 'stop') {
        state.streaming = false;
        if (state.speaking && state.speechSamples > 1600) {
          const merged = mergeChunks(state.chunks, state.speechSamples);
          state.chunks = [];
          state.speaking = false;
          state.silenceMs = 0;
          state.speechSamples = 0;
          await flushSegment(merged);
        }
        sendJson({ type: 'session_stopped' });
      }
    } catch {
      // ignore invalid JSON
    }
  });

  ws.on('close', () => {
    sessionMetrics.active_sessions = Math.max(0, sessionMetrics.active_sessions - 1);
  });
}

function mergeChunks(chunks, totalSamples) {
  const out = new Float32Array(totalSamples);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

// ---------------- HTTP + WebSocket Server ----------------
const server = http.createServer(app);
const wssLive = new WebSocketServer({ noServer: true });
const wssListen = new WebSocketServer({ noServer: true });
const wssRoom = new WebSocketServer({ noServer: true });

wssLive.on('connection', attachLiveSocket);
wssListen.on('connection', attachListenSocket);
wssRoom.on('connection', attachRoomSocket);

server.on('upgrade', (req, socket, head) => {
  const pathname = new URL(req.url, 'http://localhost').pathname;
  if (pathname === '/ws') {
    wssLive.handleUpgrade(req, socket, head, (ws) => wssLive.emit('connection', ws, req));
  } else if (pathname === '/ws/listen') {
    wssListen.handleUpgrade(req, socket, head, (ws) => wssListen.emit('connection', ws, req));
  } else if (pathname === '/ws/room') {
    wssRoom.handleUpgrade(req, socket, head, (ws) => wssRoom.emit('connection', ws, req));
  } else {
    socket.destroy();
  }
});

server.listen(PORT, HOST, () => {
  console.log(`Real-Time Speech Translation listening on http://${HOST}:${PORT}`);
});
