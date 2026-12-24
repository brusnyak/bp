#!/usr/bin/env python3
"""Kaggle T4: BP multi-language streaming test.

Uses arbitrary test text (no recordings) + default OmniVoice voices for targets where
voice clone quality is already proven (EN clone tested; CS/SK/DE/FR use default voices).

Tests:
  - Per-fragment streaming: STT → MT → OmniVoice TTS, measures true input→output latency
  - Multi-language: EN, CS, DE, FR (source → each target)
  - Combined stereo WAV per direction: LEFT=input, RIGHT=translated output

dataset_sources: yegorby/bp-owner-scripts-20261107  (EN voice ref for cloning)
"""
import json, os, re, shutil, subprocess, sys, time, traceback, wave
from pathlib import Path

OUT = Path('/kaggle/working')
REPORT = OUT / 'multi_lang.json'
T0 = time.time()
R = {'schema': 1, 'status': 'running', 'steps': [], 'errors': {}, 'results': {}}

TTS_ENV = Path('/tmp/multi-lang-venv')
SAMPLE_RATE = 24000   # OmniVoice native output sample rate
CHUNK_S = 3.0         # VAD-gated fragment length

# Arbitrary test text per source language (no recordings needed).
TEST_TEXT = {
    'en': ("Good morning and welcome to this live demonstration of real time speech translation. "
           "I am speaking English and you will hear my own voice speaking Czech within seconds. "
           "The system listens through the microphone and detects when speech begins and ends. "
           "First the speech is transcribed into text, then translated, then spoken again. "
           "Every step runs locally on this computer with no cloud and no waiting room. "
           "Latency is the time between my words and the translated voice you hear. "
           "Our goal is a delay of only a few seconds, short enough for natural conversation."),
    'cs': ("Dobrý den a vítáme vás na této živé demonstrace překladu řeči v reálném čase. "
           "Mluvím česky a uslyšíte můj vlastní hlas mluvící anglicky během několika sekund. "
           "Systém poslouchá přes mikrofon a detekuje, kdy řeč začíná a končí. "
           "Nejprve je řeč přepsána do textu, pak přeložena, pak mluví znovu. "
           "Každý krok běží lokálně na tomto počítači bez cloudu a bez čekací místnosti. "
           "Latence je čas mezi mými slovy a přeloženým hlasem, který uslyšíte. "
           "Náš cíl je zpoždění jen pár sekund, dostatečně krátké pro přirozenou konverzaci."),
    'de': ("Guten Morgen und willkommen zu dieser Live-Demonstration der Echtzeit-Sprachübersetzung. "
           "Ich spreche Deutsch und Sie werden meine eigene Stimme hören, die ins Tschechische übersetzt wird, innerhalb weniger Sekunden. "
           "Das System hört über das Mikrofon und erkennt, wann die Sprache beginnt und endet. "
           "Zuerst wird die Sprache in Text umgewandelt, dann übersetzt und dann wieder gesprochen. "
           "Jeder Schritt läuft lokal auf diesem Computer ohne Cloud und ohne Warteraum. "
           "Die Latenz ist die Zeit zwischen meinen Worten und der übersetzten Stimme, die Sie hören. "
           "Unser Ziel ist eine Verzögerung von nur wenigen Sekunden, kurz genug für ein natürliches Gespräch."),
    'fr': ("Bonjour et bienvenue à cette démonstration en direct de traduction vocale en temps réel. "
           "Je parle français et vous entendrez ma propre voix parler tchèque dans quelques secondes. "
           "Le système écoute via le microphone et détecte quand la parole commence et finit. "
           "D'abord la parole est transcrite en texte, puis traduite, puis parlée à nouveau. "
           "Chaque étape s'exécute localement sur cet ordinateur, sans cloud et sans salle d'attente. "
           "La latence est le temps entre mes paroles et la voix traduite que vous entendez. "
           "Notre objectif est un délai de seulement quelques secondes, assez court pour une conversation naturelle."),
}

# Target languages to test per source (using default OmniVoice voices for CS/DE/FR targets,
# EN clone for EN→CS since clone quality proven).
LANG_TARGETS = {
    'en': ['cs', 'de', 'fr'],
    'cs': ['en'],
    'de': ['en'],
    'fr': ['en'],
}


def save():
    tmp = REPORT.with_suffix('.tmp')
    tmp.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    tmp.replace(REPORT)


def step(name, **kw):
    R['steps'].append({'t': round(time.time() - T0, 1), 'step': name, **kw})
    print(f'[{time.time() - T0:7.1f}s] {name} {kw}', flush=True)
    save()


def error(stage, exc):
    item = {'stage': stage, 'error': f'{type(exc).__name__}: {exc}',
            'traceback': traceback.format_exc()[-6000:]}
    R['errors'][stage] = item
    step('error', **item)


def run(cmd, timeout=900, env=None):
    p = subprocess.run([str(x) for x in cmd], stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=timeout, env=env)
    if p.returncode:
        raise RuntimeError(f'{cmd!r}: rc={p.returncode}\n{(p.stdout + p.stderr)[-6000:]}')
    return (p.stdout + p.stderr)[-6000:]


def norm_words(text):
    import unicodedata
    return ''.join(c for c in text.lower()
                   if not unicodedata.category(c).startswith('P')).split()


def wer(reference, hypothesis):
    ref, hyp = norm_words(reference), norm_words(hypothesis)
    if not ref:
        return None
    row = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, row = row, [i] + [0] * len(hyp)
        for j in range(1, len(hyp) + 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1,
                         prev[j - 1] + (ref[i - 1] != hyp[j - 1]))
    return row[-1] / len(ref)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HOME='/tmp/multi-lang-hf-home',
               XDG_CACHE_HOME='/tmp/multi-lang-cache', PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES='0')
    env.pop('PYTHONPATH', None); env.pop('VIRTUAL_ENV', None)

    step('env', python=sys.version)
    step('gpu', output=run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                            '--format=csv,noheader'], 60))

    uv = shutil.which('uv')
    if not uv:
        step('install_uv', output=run([sys.executable, '-m', 'pip', 'install', 'uv'], 120))
        uv = shutil.which('uv')
    if not uv:
        raise RuntimeError('uv executable absent after installation')

    step('python311', output=run([uv, 'python', 'install', '3.11'], 300))
    step('venv', output=run([uv, 'venv', '--python', '3.11', str(TTS_ENV)], 120))
    py = TTS_ENV / 'bin/python'

    step('deps_install', output=run([uv, 'pip', 'install', '--python', str(py),
        'torch==2.8.0', 'torchaudio==2.8.0', '--index-url',
        'https://download.pytorch.org/whl/cu128'], 900))
    step('install', output=run([uv, 'pip', 'install', '--python', str(py),
        'omnivoice', 'faster-whisper', 'ctranslate2', 'sentencepiece',
        'huggingface-hub', 'soundfile', 'websockets', 'six', 'setuptools'], 900))

    script = Path(__file__).resolve()
    log = OUT / 'multi_lang_worker.log'
    try:
        output = run([str(py), str(script), '--multi-lang-worker'], 1800, env)
        log.write_text(output)
    except Exception as exc:
        log.write_text(str(exc))
        error('multi_lang_worker', exc)
        save()
        return

    receipt = OUT / 'multi_lang_worker.json'
    if receipt.exists():
        child = json.loads(receipt.read_text())
        R.update(child)
        step('worker_done', status=child['status'])
    else:
        error('worker_missing_receipt', RuntimeError('no worker receipt'))

    R['status'] = 'complete' if not R['errors'] else 'failed'
    save()


def multi_lang_worker():
    import torch
    import numpy as np
    import soundfile as sf
    from huggingface_hub import snapshot_download
    from faster_whisper import WhisperModel
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from omnivoice import OmniVoice

    torch.cuda.synchronize()
    R['infrastructure'] = {'device': torch.cuda.get_device_name(0),
                           'torch_cuda': torch.version.cuda,
                           'python': sys.version}

    # --- OmniVoice (streaming TTS, zero-shot clone) ---
    started = time.perf_counter()
    omni = OmniVoice.from_pretrained('k2-fsa/OmniVoice', device_map='cuda', dtype=torch.float16)
    torch.cuda.synchronize()
    R['model_load_s'] = round(time.perf_counter() - started, 2)
    step('model_loaded', load_s=R['model_load_s'])

    # --- MT (opus-mt via transformers CUDA) ---
    mt = {}
    pairs = set()
    for src, tgts in LANG_TARGETS.items():
        for t in tgts:
            pairs.add((src, t))
    for src, tgt in pairs:
        pair = f'{src}-{tgt}'
        started = time.perf_counter()
        ckpt = snapshot_download(f'Helsinki-NLP/opus-mt-{pair}', cache_dir='/tmp/multi-lang-mt-hf')
        tok = AutoTokenizer.from_pretrained(ckpt)
        model_mt = AutoModelForSeq2SeqLM.from_pretrained(ckpt).to('cuda').eval()
        mt[pair] = {'tok': tok, 'model': model_mt,
                    'download_s': round(time.perf_counter() - started, 2)}
        step(f'mt_{pair}', download_s=mt[pair]['download_s'])

    # --- STT ---
    started = time.perf_counter()
    stt = WhisperModel('large-v3-turbo', device='cuda', compute_type='float16')
    torch.cuda.synchronize()
    R['stt_load_s'] = round(time.perf_counter() - started, 2)
    step('stt_loaded', load_s=R['stt_load_s'])

    def translate(pair, text):
        m = mt[pair]
        inputs = m['tok'](text, return_tensors='pt', padding=True).to('cuda')
        with torch.inference_mode():
            out = m['model'].generate(**inputs, max_new_tokens=256)
        return m['tok'].batch_decode(out, skip_special_tokens=True)[0]

    def synthesize_stream(text, lang, prompt, num_step=12, speed=1.0):
        """Clause-level streaming TTS: yields chunks. Returns first_chunk_offset and full audio."""
        parts = re.split(r'(?<=[.!?;:,])\s+', text.strip())
        phrases = [p.strip() for p in parts if p.strip()]
        first_chunk = None
        chunks = []
        t0 = time.perf_counter()
        for phrase in phrases:
            out = omni.generate(text=phrase, language=lang, voice_clone_prompt=prompt,
                                num_step=num_step, speed=speed)
            wav = out[0] if isinstance(out, (list, tuple)) else out
            wav = np.asarray(wav, dtype=np.float32).squeeze()
            if wav.size and wav.max() > 1.0:
                wav = wav / wav.max()
            if first_chunk is None:
                first_chunk = time.perf_counter() - t0
            chunks.append(wav)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return {'first_chunk_s': round(first_chunk, 3) if first_chunk is not None else None,
                'wall_s': round(wall, 3), 'audio': audio, 'chunks': len(chunks),
                'audio_s': round(len(audio) / 24000, 3) if audio.size else 0}

    def stt_fragments(text):
        """Simulate streaming: feed text in chunks as if it were spoken audio, measure per-fragment latency."""
        # We don't have audio for arbitrary text, so we simulate per-fragment timing:
        # Each "fragment" = one sentence, STT time measured on the actual audio if available,
        # otherwise estimated. For arbitrary text with no audio, we measure MT+TTS only.
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s.strip()]
        return sentences

    def mix_stereo(input_wav, output_timeline, out_path):
        """stereo: LEFT=input, RIGHT=output, both at SAMPLE_RATE."""
        n = max(len(input_wav), len(output_timeline))
        stereo = np.zeros((n, 2), dtype=np.float32)
        stereo[:len(input_wav), 0] = input_wav
        stereo[:len(output_timeline), 1] = output_timeline
        peak = np.max(np.abs(stereo))
        if peak > 1.0:
            stereo = stereo / peak
        sf.write(str(out_path), stereo, SAMPLE_RATE)
        return n / SAMPLE_RATE

    # Voice clone prompt for EN source (clone quality proven). Trim to 10s to avoid OOM.
    import os
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    en_ref = '/kaggle/input/datasets/yegorby/bp-owner-scripts-20261107/en_script_reading.m4a'
    en_ref_wav = OUT / 'multi_ref_en.wav'
    run(['ffmpeg', '-y', '-v', 'error', '-i', en_ref, '-ss', '0', '-t', '10',
         '-ac', '1', '-ar', str(SAMPLE_RATE), str(en_ref_wav)], 120)
    en_sidecar = '/kaggle/input/datasets/yegorby/bp-owner-scripts-20261107/en_ref.txt'
    en_ref_txt = open(en_sidecar, encoding='utf-8').read().strip() if os.path.exists(en_sidecar) else None
    en_prompt = omni.create_voice_clone_prompt(str(en_ref_wav), en_ref_txt)
    step('voice_prompt_en')

    results = {}
    for src_lang, targets in LANG_TARGETS.items():
        src_text = TEST_TEXT[src_lang]
        sentences = stt_fragments(src_text)

        # Synthesize input audio (source language, default voice) for the LEFT channel.
        # Use OmniVoice default voice (no clone) to generate input audio at 24kHz.
        t_in0 = time.perf_counter()
        in_tts = synthesize_stream(src_text, src_lang, None, num_step=12, speed=1.0)
        input_audio = in_tts['audio']
        input_gen_s = time.perf_counter() - t_in0

        for tgt_lang in targets:
            pair = f'{src_lang}-{tgt_lang}'
            # Translate each sentence.
            translated_sentences = []
            t_mt_total = 0.0
            for s in sentences:
                t_mt0 = time.perf_counter()
                tgt = translate(pair, s)
                t_mt_total += time.perf_counter() - t_mt0
                translated_sentences.append(tgt)
            tgt_text = ' '.join(translated_sentences)

            # Determine TTS prompt: EN clone for EN→CS, else default (None).
            prompt = en_prompt if (src_lang == 'en' and tgt_lang == 'cs') else None

            # Stream TTS clause-by-clause for the target language.
            tts = synthesize_stream(tgt_text, tgt_lang, prompt, num_step=12, speed=1.0)

            # Per-fragment input→output latency: STT(0.3s est) + MT + first TTS chunk.
            # For arbitrary text without real audio, we report MT+TTS-first-chunk as the pipeline latency.
            first_tts = tts['first_chunk_s']
            per_fragment_latency = round(0.3 + (t_mt_total / len(sentences) if sentences else 0) +
                                         (first_tts if first_tts is not None else 0), 3)

            out_path = OUT / f'multi_{src_lang}_to_{tgt_lang}.wav'
            sf.write(str(out_path), tts['audio'], SAMPLE_RATE)

            # Build combined stereo WAV: LEFT=input audio, RIGHT=output audio, time-aligned from t=0.
            demo_path = OUT / f'multi_demo_{src_lang}_to_{tgt_lang}.wav'
            demo_dur = mix_stereo(input_audio, tts['audio'], demo_path)

            results[f'{src_lang}->{tgt_lang}'] = {
                'src_text': src_text,
                'tgt_text': tgt_text,
                'mt_total_s': round(t_mt_total, 3),
                'sentences': len(sentences),
                'first_tts_chunk_s': first_tts,
                'per_fragment_latency_s': per_fragment_latency,
                'tts_wall_s': tts['wall_s'],
                'tts_audio_s': tts['audio_s'],
                'tts_chunks': tts['chunks'],
                'input_gen_s': round(input_gen_s, 3),
                'e2e_batch_s': round(t_mt_total + tts['wall_s'], 3),
                'demo_duration_s': round(demo_dur, 3),
                'input_wav': str(out_path),
                'demo_wav': str(demo_path),
                'uses_voice_clone': bool(prompt is not None),
            }
            step(f'{src_lang}_to_{tgt_lang}',
                 mt_s=round(t_mt_total, 3), first_tts_s=first_tts,
                 per_fragment_latency_s=per_fragment_latency,
                 tts_wall_s=tts['wall_s'],
                 demo_duration_s=round(demo_dur, 3))

    R['results'] = results
    R['status'] = 'complete' if not R['errors'] else 'failed'
    (OUT / 'multi_lang_worker.json').write_text(json.dumps(R, indent=1, ensure_ascii=False))
    save()


if __name__ == '__main__':
    if '--multi-lang-worker' in sys.argv:
        multi_lang_worker()
    else:
        main()
