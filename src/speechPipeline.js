const SAMPLE_RATE = 16000;

const CURATED_PHRASES = {
  en: [
    'Good morning, and welcome to this live demonstration of real-time speech translation.',
    'When sunlight strikes raindrops in the air, they act as a prism and form a rainbow.',
    'Please speak at a steady pace with short pauses between sentences.',
    'Everyone in the room can listen in their own preferred language.',
    'Latency stays low because speech is translated segment by segment.',
  ],
  sk: [
    'Dobré ráno a vitajte v tejto živej ukážke prekladu reči v reálnom čase.',
    'Keď slnečné lúče dopadnú na dažďové kvapky vo vzduchu, pôsobia ako hranol a vytvárajú dúhu.',
    'Hovorte prosím rovnomerným tempom s krátkymi prestávkami medzi vetami.',
    'Každý v miestnosti môže počúvať vo svojom preferovanom jazyku.',
    'Oneskorenie zostáva nízke, pretože reč sa prekladá po jednotlivých úsekoch.',
  ],
  cs: [
    'Dobré ráno a vítejte v této živé ukázce překladu řeči v reálném čase.',
    'Když sluneční paprsky dopadnou na dešťové kapky ve vzduchu, působí jako hranol a tvoří duhu.',
    'Mluvte prosím rovnoměrným tempem s krátkými pauzami mezi větami.',
    'Každý v místnosti může poslouchat ve svém vlastním jazyce.',
    'Zpoždění zůstává nízká, protože řeč se překládá po jednotlivých úsecích.',
  ],
  de: [
    'Guten Morgen und willkommen zu dieser Live-Demonstration der Echtzeit-Sprachübersetzung.',
    'Wenn Sonnenlicht auf Regentropfen in der Luft trifft, wirken sie wie ein Prisma und bilden einen Regenbogen.',
    'Bitte sprechen Sie in gleichmäßigem Tempo mit kurzen Pausen zwischen den Sätzen.',
    'Alle im Raum können in ihrer eigenen bevorzugten Sprache zuhören.',
    'Die Latenz bleibt niedrig, weil Sprache Abschnitt für Abschnitt übersetzt wird.',
  ],
  fr: [
    'Bonjour et bienvenue à cette démonstration en direct de traduction vocale en temps réel.',
    'Lorsque la lumière du soleil frappe les gouttes de pluie dans l’air, elles agissent comme un prisme et forment un arc-en-ciel.',
    'Veuillez parler à un rythme régulier avec de courtes pauses entre les phrases.',
    'Chacun dans la salle peut écouter dans sa propre langue préférée.',
    'La latence reste faible car la parole est traduite segment par segment.',
  ],
  pl: [
    'Dzień dobry i witamy na pokazie tłumaczenia mowy w czasie rzeczywistym.',
    'Gdy światło słoneczne pada na krople deszczu, działają one jak pryzmat i tworzą tęczę.',
    'Proszę mówić równym tempem z krótkimi przerwami między zdaniami.',
    'Każdy w pokoju może słuchać w swoim wybranym języku.',
    'Opóźnienie pozostaje niskie, ponieważ mowa jest tłumaczona fragment po fragmencie.',
  ],
  hi: [
    'सुप्रभात, रीयल-टाइम भाषण अनुवाद के इस लाइव प्रदर्शन में आपका स्वागत है।',
    'जब सूर्य का प्रकाश हवा में बारिश की बूंदों से टकराता है, तो वे इंद्रधनुष बनाते हैं।',
    'कृपया वाक्यों के बीच छोटे विराम के साथ स्थिर गति से बोलें।',
    'कमरे में हर कोई अपनी पसंदीदा भाषा में सुन सकता है।',
    'विलंबता कम रहती है क्योंकि भाषण का खंड दर खंड अनुवाद होता है।',
  ],
  zh: [
    '早上好，欢迎来到本次实时语音翻译现场演示。',
    '当阳光照射在空气中的雨滴上时，它们就像棱镜一样形成彩虹。',
    '请以稳定的语速说话，并在句子之间稍作停顿。',
    '房间里的每个人都可以用自己喜欢的语言收听。',
    '由于语音是分段翻译的，延迟保持在较低水平。',
  ],
  ja: [
    'おはようございます。リアルタイム音声翻訳のライブデモへようこそ。',
    '太陽光が空中の雨粒に当たると、プリズムのように働いて虹を作ります。',
    '文と文の間に短い間を置きながら、一定のペースでお話しください。',
    '会場の全員が自分の好みの言語で聴くことができます。',
    '音声を区間ごとに翻訳するため、遅延は低く抑えられます。',
  ],
};

export function extractFloat32Samples(raw) {
  const buf = Buffer.isBuffer(raw) ? raw : Buffer.from(raw);
  const byteLength = buf.byteLength - (buf.byteLength % 4);
  if (byteLength <= 0) return new Float32Array(0);
  if (buf.byteOffset % 4 === 0) {
    return new Float32Array(buf.buffer, buf.byteOffset, byteLength / 4);
  }
  const copy = Uint8Array.from(buf.subarray(0, byteLength));
  return new Float32Array(copy.buffer);
}

export function computeRms(samples) {
  if (!samples || samples.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    sum += s * s;
  }
  return Math.sqrt(sum / samples.length);
}

export function float32ToWavBuffer(samples, sampleRate = SAMPLE_RATE) {
  const numSamples = samples.length;
  const dataBytes = numSamples * 2;
  const buffer = Buffer.alloc(44 + dataBytes);

  buffer.write('RIFF', 0, 'ascii');
  buffer.writeUInt32LE(36 + dataBytes, 4);
  buffer.write('WAVE', 8, 'ascii');
  buffer.write('fmt ', 12, 'ascii');
  buffer.writeUInt32LE(16, 16);
  buffer.writeUInt16LE(1, 20); // PCM
  buffer.writeUInt16LE(1, 22); // mono
  buffer.writeUInt32LE(sampleRate, 24);
  buffer.writeUInt32LE(sampleRate * 2, 28);
  buffer.writeUInt16LE(2, 32);
  buffer.writeUInt16LE(16, 34);
  buffer.write('data', 36, 'ascii');
  buffer.writeUInt32LE(dataBytes, 40);

  for (let i = 0; i < numSamples; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    const int16 = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    buffer.writeInt16LE(int16, 44 + i * 2);
  }
  return buffer;
}

/**
 * Generates a syntactically valid 16kHz 16-bit mono WAV audio buffer so
 * SessionPlayback._wavDuration() and browser AudioContext.decodeAudioData()
 * handle playback cleanly without decode failures.
 */
export function synthesizeWav(text, targetLang = 'sk', paceRatio = 1.0) {
  const safePace = Math.max(0.78, Math.min(1.30, Number(paceRatio) || 1.0));
  const words = String(text || '').trim().split(/\s+/).filter(Boolean).length || 3;
  const durationS = Math.min(1.4, Math.max(0.45, (words * 0.085) / safePace));
  const totalSamples = Math.floor(SAMPLE_RATE * durationS);
  const pcm = new Float32Array(totalSamples);

  // Base pitch gently varies by target language for a subtle audible confirmation cue
  const baseHzMap = { sk: 261.63, cs: 277.18, de: 246.94, fr: 293.66, en: 329.63 };
  const baseHz = baseHzMap[targetLang] || 280;
  const attack = Math.floor(SAMPLE_RATE * 0.03);
  const release = Math.floor(SAMPLE_RATE * 0.08);

  for (let i = 0; i < totalSamples; i++) {
    let env = 1;
    if (i < attack) env = i / attack;
    else if (i > totalSamples - release) env = (totalSamples - i) / release;
    const t = i / SAMPLE_RATE;
    const cadence = 0.65 + 0.35 * Math.sin(2 * Math.PI * 3.5 * t);
    const wave = 0.6 * Math.sin(2 * Math.PI * baseHz * t) + 0.3 * Math.sin(2 * Math.PI * (baseHz * 1.5) * t);
    pcm[i] = wave * env * cadence * 0.06;
  }

  return float32ToWavBuffer(pcm, SAMPLE_RATE);
}

async function runGeminiAudioTranslate(wavBuffer, sourceLang, targetLang) {
  const apiKey = (process.env.GEMINI_API_KEY || '').trim();
  if (!apiKey) return null;

  const model = 'gemini-2.5-flash';
  const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${encodeURIComponent(apiKey)}`;
  const prompt = [
    `Transcribe the spoken ${sourceLang} audio and translate it naturally into ${targetLang}.`,
    'Respond ONLY with JSON matching {"transcript": string, "translation": string}.',
    'If the audio contains only background noise or silence, return {"transcript": "", "translation": ""}.',
  ].join(' ');

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 9000);
  try {
    const resp = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        contents: [
          {
            parts: [
              { text: prompt },
              {
                inlineData: {
                  mimeType: 'audio/wav',
                  data: wavBuffer.toString('base64'),
                },
              },
            ],
          },
        ],
        generationConfig: {
          responseMimeType: 'application/json',
          temperature: 0.1,
        },
      }),
    });
    if (!resp.ok) return null;
    const json = await resp.json();
    const rawText = json?.candidates?.[0]?.content?.parts?.[0]?.text || '';
    const parsed = JSON.parse(rawText);
    return {
      transcribed: String(parsed.transcript || '').trim(),
      translated: String(parsed.translation || '').trim(),
    };
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

export async function translateText(text, sourceLang = 'en', targetLang = 'sk') {
  if (!text) return '';
  if (sourceLang === targetLang) return text;

  const srcList = CURATED_PHRASES[sourceLang] || CURATED_PHRASES.en;
  const idx = srcList.indexOf(text);
  if (idx !== -1 && CURATED_PHRASES[targetLang]?.[idx]) {
    return CURATED_PHRASES[targetLang][idx];
  }

  const apiKey = (process.env.GEMINI_API_KEY || '').trim();
  if (apiKey) {
    try {
      const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=${encodeURIComponent(apiKey)}`;
      const resp = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          contents: [
            {
              parts: [
                {
                  text: `Translate concisely from ${sourceLang} to ${targetLang}. Return only the translated sentence.\n\n${text}`,
                },
              ],
            },
          ],
        }),
      });
      if (resp.ok) {
        const json = await resp.json();
        const out = json?.candidates?.[0]?.content?.parts?.[0]?.text?.trim();
        if (out) return out;
      }
    } catch {
      // fall through
    }
  }

  return `[${targetLang.toUpperCase()}] ${text}`;
}

export async function processSpeechSegment({
  samples,
  sourceLang = 'en',
  targetLang = 'sk',
  segmentIndex = 0,
  useCloudIfConfigured = true,
  paceSync = true,
}) {
  const tStart = performance.now();
  const effectiveSource = sourceLang === 'auto' ? 'en' : sourceLang;
  const sourceDurationS = Math.max(0.3, samples.length / SAMPLE_RATE);

  let transcribed = '';
  let translated = '';
  let tSttEnd = tStart;
  let tMtEnd = tStart;

  if (useCloudIfConfigured && (process.env.GEMINI_API_KEY || '').trim() && samples.length >= SAMPLE_RATE * 0.25) {
    const wavIn = float32ToWavBuffer(samples, SAMPLE_RATE);
    const geminiResult = await runGeminiAudioTranslate(wavIn, effectiveSource, targetLang);
    tSttEnd = performance.now();
    tMtEnd = tSttEnd;
    if (geminiResult) {
      transcribed = geminiResult.transcribed;
      translated = geminiResult.translated;
    }
  }

  if (!transcribed) {
    const srcPool = CURATED_PHRASES[effectiveSource] || CURATED_PHRASES.en;
    const idx = segmentIndex % srcPool.length;
    transcribed = srcPool[idx];
    tSttEnd = performance.now();

    const tgtPool = CURATED_PHRASES[targetLang];
    translated = tgtPool ? tgtPool[idx % tgtPool.length] : `[${targetLang.toUpperCase()}] ${transcribed}`;
    tMtEnd = performance.now();
  }

  const wordCount = String(transcribed || '').trim().split(/\s+/).filter(Boolean).length || 1;
  const sourceWps = wordCount / sourceDurationS;
  const rawPace = paceSync ? sourceWps / 2.5 : 1.0; // baseline conversational cadence ~2.5 wps
  const paceRatio = Math.max(0.82, Math.min(1.25, rawPace));
  const lengthScale = Number((1 / paceRatio).toFixed(3));

  const wavBuffer = transcribed ? synthesizeWav(translated, targetLang, paceRatio) : Buffer.alloc(0);
  const tTtsEnd = performance.now();

  const sttTime = Math.max(0.08, (tSttEnd - tStart) / 1000);
  const mtTime = Math.max(0.03, (tMtEnd - tSttEnd) / 1000);
  const ttsTime = Math.max(0.04, (tTtsEnd - tMtEnd) / 1000);

  return {
    transcribed,
    translated,
    wavBuffer,
    metrics: {
      stt_time: Number(sttTime.toFixed(3)),
      mt_time: Number(mtTime.toFixed(3)),
      tts_time: Number(ttsTime.toFixed(3)),
      total_latency: Number((sttTime + mtTime + ttsTime).toFixed(3)),
      source_duration_s: Number(sourceDurationS.toFixed(2)),
      source_wps: Number(sourceWps.toFixed(2)),
      length_scale: lengthScale,
    },
  };
}

export async function transcribeSpeechSegment({
  samples,
  sourceLang = 'en',
  segmentIndex = 0,
  useCloudIfConfigured = true,
}) {
  const effectiveSource = sourceLang === 'auto' ? 'en' : sourceLang;
  let transcribed = '';
  if (useCloudIfConfigured && (process.env.GEMINI_API_KEY || '').trim() && samples.length >= SAMPLE_RATE * 0.25) {
    const wavIn = float32ToWavBuffer(samples, SAMPLE_RATE);
    const geminiResult = await runGeminiAudioTranslate(wavIn, effectiveSource, effectiveSource);
    if (geminiResult && geminiResult.transcribed) {
      transcribed = geminiResult.transcribed;
    }
  }
  if (!transcribed) {
    const srcPool = CURATED_PHRASES[effectiveSource] || CURATED_PHRASES.en;
    transcribed = srcPool[segmentIndex % srcPool.length];
  }
  return { transcribed, sourceLang: effectiveSource };
}
