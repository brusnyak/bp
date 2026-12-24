import crypto from 'node:crypto';
import QRCode from 'qrcode';
import { decodeAccessToken } from './auth.js';
import {
  extractFloat32Samples,
  computeRms,
  transcribeSpeechSegment,
  translateText,
  synthesizeWav,
} from './speechPipeline.js';

const rooms = new Map();

function randomRoomCode() {
  const alphabet = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
  let code = '';
  for (let i = 0; i < 6; i++) {
    code += alphabet[crypto.randomInt(alphabet.length)];
  }
  return code;
}

export function getOrCreateRoom(roomId, ownerId = null) {
  const id = String(roomId || randomRoomCode()).trim().toUpperCase().slice(0, 24);
  if (!rooms.has(id)) {
    rooms.set(id, {
      id,
      ownerId,
      createdAt: Date.now(),
      speakers: new Map(), // sessionId -> { ws, id, name, lang, mode }
      listeners: new Map(), // sessionId -> { ws, id, name, lang, mode }
    });
  }
  return rooms.get(id);
}

export function getRoomSummary(roomId) {
  const id = String(roomId || '').trim().toUpperCase();
  const room = rooms.get(id);
  if (!room) return null;
  const languages = {};
  for (const lis of room.listeners.values()) {
    languages[lis.lang] = (languages[lis.lang] || 0) + 1;
  }
  return {
    room_id: room.id,
    listeners: room.listeners.size,
    speakers: room.speakers.size,
    languages,
  };
}

export function listRooms() {
  return [...rooms.values()].map((room) => ({
    room_id: room.id,
    listeners: room.listeners.size,
    speakers: room.speakers.size,
    created_at: room.createdAt,
  }));
}

export async function renderRoomQrSvg(url) {
  return QRCode.toString(url, { type: 'svg', margin: 2, width: 220 });
}

function safeSend(ws, payload) {
  if (ws && ws.readyState === 1) {
    ws.send(typeof payload === 'string' ? payload : JSON.stringify(payload));
  }
}

function safeSendBinary(ws, buf) {
  if (ws && ws.readyState === 1 && buf && buf.length) {
    ws.send(buf, { binary: true });
  }
}

function createRoomVadRunner({ onSegment }) {
  let chunks = [];
  let speaking = false;
  let silenceMs = 0;
  let speechSamples = 0;
  let segmentIndex = 0;

  async function flush() {
    if (!speaking || speechSamples < 1600) {
      chunks = [];
      speaking = false;
      silenceMs = 0;
      speechSamples = 0;
      return;
    }
    const merged = new Float32Array(speechSamples);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    chunks = [];
    speaking = false;
    silenceMs = 0;
    speechSamples = 0;
    const idx = segmentIndex++;
    await onSegment(merged, idx);
  }

  async function pushPcm(rawData, onLevel) {
    const samples = extractFloat32Samples(rawData);
    if (!samples.length) return;
    const rms = computeRms(samples);
    if (onLevel) onLevel(rms, rms >= 0.012);

    const frameMs = (samples.length / 16000) * 1000;
    if (rms >= 0.012) {
      speaking = true;
      silenceMs = 0;
      chunks.push(samples);
      speechSamples += samples.length;
    } else if (speaking) {
      chunks.push(samples);
      silenceMs += frameMs;
      speechSamples += samples.length;
    }

    const totalMs = (speechSamples / 16000) * 1000;
    if (speaking && (silenceMs >= 500 || totalMs >= 3200)) {
      await flush();
    }
  }

  return { pushPcm, flush };
}

export function attachListenSocket(ws, req) {
  const url = new URL(req.url, 'http://localhost');
  const roomCode = (url.searchParams.get('room') || '').trim().toUpperCase();
  const token = url.searchParams.get('token') || '';
  const guestId = decodeAccessToken(token);
  if (!guestId) {
    ws.close(4401, 'Invalid session token');
    return;
  }
  if (!roomCode) {
    safeSend(ws, { type: 'error', message: 'Missing room code' });
    ws.close(1008, 'Missing room code');
    return;
  }

  const role = url.searchParams.get('role') === 'speaker' ? 'speaker' : 'listener';
  const sessionId = crypto.randomBytes(8).toString('hex');
  const room = getOrCreateRoom(roomCode, role === 'speaker' ? guestId : null);
  const participant = {
    ws,
    id: sessionId,
    name: (url.searchParams.get('name') || (role === 'speaker' ? 'Presenter' : 'Listener')).slice(0, 40),
    lang: (url.searchParams.get('lang') || 'en').slice(0, 12),
  };

  if (role === 'speaker') {
    room.speakers.set(sessionId, participant);
  } else {
    room.listeners.set(sessionId, participant);
  }

  safeSend(ws, {
    type: 'joined',
    room_id: room.id,
    session_id: sessionId,
    role,
    listeners: room.listeners.size,
  });

  const vadRunner = createRoomVadRunner({
    onSegment: async (merged, idx) => {
      const sourceLang = participant.lang || 'en';
      const base = await transcribeSpeechSegment({
        samples: merged,
        sourceLang,
        segmentIndex: idx,
      });
      if (!base.transcribed) return;

      const nowIso = new Date().toISOString();
      // Echo caption to presenter(s)
      for (const sp of room.speakers.values()) {
        safeSend(sp.ws, {
          type: 'room_caption',
          speaker: participant.name,
          source: base.transcribed,
          translated: base.transcribed,
          lang: sourceLang,
          listeners: room.listeners.size,
          time: nowIso,
        });
      }

      // Group listeners by target language to reuse translations + audio
      const byLang = new Map();
      for (const lis of room.listeners.values()) {
        const tgt = lis.lang || 'en';
        if (!byLang.has(tgt)) byLang.set(tgt, []);
        byLang.get(tgt).push(lis);
      }

      for (const [tgtLang, group] of byLang.entries()) {
        const textOut =
          tgtLang === sourceLang
            ? base.transcribed
            : await translateText(base.transcribed, sourceLang, tgtLang);
        const wav = synthesizeWav(textOut, tgtLang);
        for (const lis of group) {
          safeSend(lis.ws, {
            type: 'room_caption',
            speaker: participant.name,
            source: base.transcribed,
            translated: textOut,
            lang: tgtLang,
            time: nowIso,
          });
          safeSendBinary(lis.ws, wav);
        }
      }
    },
  });

  ws.on('message', async (data, isBinary) => {
    if (isBinary) {
      if (role === 'speaker') {
        await vadRunner.pushPcm(data);
      }
      return;
    }
    try {
      const msg = JSON.parse(data.toString());
      if (msg.type === 'join') {
        if (msg.name) participant.name = String(msg.name).slice(0, 40);
        if (msg.source_lang) participant.lang = String(msg.source_lang).slice(0, 12);
        if (msg.target_lang) participant.lang = String(msg.target_lang).slice(0, 12);
      } else if (msg.type === 'set_lang' && msg.lang) {
        participant.lang = String(msg.lang).slice(0, 12);
      } else if (msg.type === 'flush' && role === 'speaker') {
        await vadRunner.flush();
      }
    } catch {
      // ignore malformed JSON
    }
  });

  ws.on('close', () => {
    room.speakers.delete(sessionId);
    room.listeners.delete(sessionId);
  });
}

export function attachRoomSocket(ws, req) {
  const url = new URL(req.url, 'http://localhost');
  const roomCode = (url.searchParams.get('room') || randomRoomCode()).trim().toUpperCase();
  const token = url.searchParams.get('token') || '';
  const guestId = decodeAccessToken(token);
  if (!guestId) {
    ws.close(4401, 'Invalid session token');
    return;
  }

  const sessionId = crypto.randomBytes(8).toString('hex');
  const role = url.searchParams.get('role') === 'listener' ? 'listener' : 'speaker';
  const lang = (url.searchParams.get('lang') || 'en').slice(0, 12);
  const name = (url.searchParams.get('name') || 'Guest').slice(0, 40);

  const room = getOrCreateRoom(roomCode, guestId);
  const member = { ws, id: sessionId, name, lang, role };
  if (role === 'speaker') {
    room.speakers.set(sessionId, member);
  } else {
    room.listeners.set(sessionId, member);
  }

  const sendJoined = () => {
    safeSend(ws, {
      type: 'joined',
      room_id: room.id,
      session_id: sessionId,
      role: member.role,
      source_lang: member.role === 'speaker' ? member.lang : undefined,
      target_lang: member.role === 'listener' ? member.lang : undefined,
      speakers: [...room.speakers.values()].map((s) => ({
        session_id: s.id,
        name: s.name,
        source_lang: s.lang,
      })),
    });
  };

  const broadcastAll = (msg, excludeId = null) => {
    for (const m of [...room.speakers.values(), ...room.listeners.values()]) {
      if (excludeId && m.id === excludeId) continue;
      safeSend(m.ws, msg);
    }
  };

  sendJoined();
  if (role === 'speaker') {
    broadcastAll(
      {
        type: 'speaker_joined',
        session_id: sessionId,
        name: member.name,
        source_lang: member.lang,
      },
      sessionId
    );
  }

  let lastLevelSent = 0;
  const vadRunner = createRoomVadRunner({
    onSegment: async (merged, idx) => {
      const sourceLang = member.lang || 'en';
      const base = await transcribeSpeechSegment({
        samples: merged,
        sourceLang,
        segmentIndex: idx,
      });
      if (!base.transcribed) return;

      const ts = new Date().toISOString();
      const recipients = [...room.speakers.values(), ...room.listeners.values()];
      const langCache = new Map();

      for (const peer of recipients) {
        if (peer.lang === sourceLang || peer.id === member.id) {
          safeSend(peer.ws, {
            type: 'transcription',
            id: member.id,
            speaker_id: member.id,
            speaker_name: member.name,
            text: base.transcribed,
            source_lang: sourceLang,
            timestamp: ts,
          });
        } else {
          if (!langCache.has(peer.lang)) {
            const tr = await translateText(base.transcribed, sourceLang, peer.lang);
            const wav = synthesizeWav(tr, peer.lang);
            langCache.set(peer.lang, { text: tr, audio_b64: wav.toString('base64') });
          }
          const out = langCache.get(peer.lang);
          safeSend(peer.ws, {
            type: 'translation',
            id: member.id,
            speaker_id: member.id,
            speaker_name: member.name,
            text: out.text,
            target_lang: peer.lang,
            audio_b64: out.audio_b64,
            timestamp: ts,
          });
        }
      }
    },
  });

  ws.on('message', async (data, isBinary) => {
    if (isBinary) {
      if (member.role === 'speaker') {
        await vadRunner.pushPcm(data, (rms, active) => {
          const now = Date.now();
          if (now - lastLevelSent > 120) {
            lastLevelSent = now;
            broadcastAll({ type: 'audio_level', id: member.id, level: rms, active });
          }
        });
      }
      return;
    }
    try {
      const msg = JSON.parse(data.toString());
      if (msg.type === 'join') {
        if (msg.name) member.name = String(msg.name).slice(0, 40);
        if (msg.source_lang) member.lang = String(msg.source_lang).slice(0, 12);
        if (msg.target_lang) member.lang = String(msg.target_lang).slice(0, 12);
        sendJoined();
      } else if (msg.type === 'set_lang' && msg.lang) {
        member.lang = String(msg.lang).slice(0, 12);
      } else if (msg.type === 'flush' && member.role === 'speaker') {
        await vadRunner.flush();
      } else if (msg.type === 'leave') {
        ws.close(1000, 'Left room');
      }
    } catch {
      // ignore invalid JSON
    }
  });

  ws.on('close', () => {
    const wasSpeaker = room.speakers.delete(sessionId);
    room.listeners.delete(sessionId);
    if (wasSpeaker) {
      broadcastAll({ type: 'speaker_left', session_id: sessionId });
    }
  });
}
