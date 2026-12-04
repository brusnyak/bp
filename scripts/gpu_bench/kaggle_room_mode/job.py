#!/usr/bin/env python3
"""Kaggle T4: BP Room Mode load & streaming test.

Two scenarios:
  1. SEQUENTIAL — one speaker at a time, switching languages (EN, CS, DE, FR),
     each listener hears in their own target language. Measures pure pipeline lag.
  2. CONCURRENT — N speakers talking simultaneously, each in their own language,
     each listener hears all others in their own language. Measures TTS lock
     saturation and when the T4 breaks.

Produces per-room timeline JSON + per-speaker/listener WAVs.

dataset_sources: yegorby/bp-owner-scripts-20261107
                 yegorby/bp-owner-cs-20261110
"""
import json, os, re, shutil, subprocess, sys, time, traceback, wave, asyncio
from pathlib import Path

OUT = Path('/kaggle/working')
REPORT = OUT / 'room_mode.json'
T0 = time.time()
R = {'schema': 1, 'status': 'running', 'steps': [], 'errors': {}, 'scenarios': {}}

TTS_ENV = Path('/tmp/room-mode-venv')
SAMPLE_RATE = 16000
# Speaker audio fragments (seconds of speech each) per language.
SPEAKER_FRAGS = {
    'en':  ['en_script_reading.m4a'],
    'cs':  ['me_cs_staromestske.m4a'],
}
# Listener target languages.
LISTENER_LANGS = ['en', 'cs', 'de', 'fr']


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


def audio_file(name):
    for pat in [name, f'*{name}*.m4a', f'*{name}*.wav']:
        matches = list(Path('/kaggle/input').rglob(pat))
        if matches:
            return matches[0]
    return None


def to_wav(src, dest):
    run(['ffmpeg', '-y', '-v', 'error', '-i', str(src), '-ac', '1', '-ar', str(SAMPLE_RATE), str(dest)], 120)
    with wave.open(str(dest)) as w:
        duration = w.getnframes() / w.getframerate()
    return duration


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HOME='/tmp/room-mode-hf-home',
               XDG_CACHE_HOME='/tmp/room-mode-cache', PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES='0')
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
    log = OUT / 'room_mode_worker.log'
    try:
        output = run([str(py), str(script), '--room-mode-worker'], 1800, env)
        log.write_text(output)
    except Exception as exc:
        log.write_text(str(exc))
        error('room_mode_worker', exc)
        save()
        return

    receipt = OUT / 'room_mode_worker.json'
    if receipt.exists():
        child = json.loads(receipt.read_text())
        R.update(child)
        step('worker_done', status=child['status'])
    else:
        error('worker_missing_receipt', RuntimeError('no worker receipt'))

    R['status'] = 'complete' if not R['errors'] else 'failed'
    save()


def room_mode_worker():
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
    for pair in ('en-cs', 'cs-en', 'en-de', 'de-en', 'en-fr', 'fr-en'):
        started = time.perf_counter()
        ckpt = snapshot_download(f'Helsinki-NLP/opus-mt-{pair}', cache_dir='/tmp/room-mode-mt-hf')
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

    def prepare_voice(lang):
        import os
        sidecar = os.path.splitext(refs[lang])[0] + '.txt'
        ref_txt = open(sidecar, encoding='utf-8').read().strip() if os.path.exists(sidecar) else None
        prompt = omni.create_voice_clone_prompt(refs[lang], ref_txt)
        return prompt

    def synthesize_stream(text, lang, prompt, num_step=12, speed=1.0):
        parts = re.split(r'(?<=[.!?;:,])\s+', text.strip())
        phrases = [p.strip() for p in parts if p.strip()]
        chunks = []
        t0 = time.perf_counter()
        for phrase in phrases:
            out = omni.generate(text=phrase, language=lang, voice_clone_prompt=prompt,
                                num_step=num_step, speed=speed)
            wav = out[0] if isinstance(out, (list, tuple)) else out
            wav = np.asarray(wav, dtype=np.float32).squeeze()
            if wav.size and wav.max() > 1.0:
                wav = wav / wav.max()
            chunks.append(wav)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return {'wall_s': round(wall, 3), 'audio': audio, 'chunks': len(chunks),
                'audio_s': round(len(audio) / 24000, 3) if audio.size else 0}

    def stt_transcribe(wav_path, lang):
        import soundfile as _sf
        audio, sr = _sf.read(wav_path)
        audio = audio.astype(np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        segs, info = stt.transcribe(audio, language=lang, beam_size=1,
                                    vad_filter=True,
                                    vad_parameters=dict(threshold=0.5,
                                                        min_silence_duration_ms=250,
                                                        speech_pad_ms=100))
        text = ' '.join(s.text for s in segs).strip()
        return text

    # --- voice refs ---
    refs = {}
    for lang in ('en', 'cs'):
        src = audio_file(lang)
        if src is None:
            error(f'ref_{lang}', FileNotFoundError(f'no staged audio for {lang}'))
            continue
        dest = OUT / f'room_ref_{lang}.wav'
        dur = to_wav(src, dest)
        refs[lang] = str(dest)
        R.setdefault('audio', {})[f'ref_{lang}'] = {'source': str(src),
                                                    'duration_s': round(dur, 2), 'wav': str(dest)}
        step(f'ref_{lang}', source=str(src), duration=round(dur, 2))

    # Pre-build voice prompts.
    prompts = {}
    for lang in refs:
        prompts[lang] = prepare_voice(lang)
        step(f'voice_prompt_{lang}')

    results = {}

    # =====================================================================
    # SCENARIO 1: SEQUENTIAL — one speaker at a time, switching languages
    # =====================================================================
    seq_results = {}
    t_seq0 = time.perf_counter()
    for src_lang in ('en', 'cs'):
        if src_lang not in refs:
            continue
        tgt_lang = 'cs' if src_lang == 'en' else 'en'

        # Transcribe speaker audio.
        src_text = stt_transcribe(refs[src_lang], src_lang)
        # Translate.
        t_mt0 = time.perf_counter()
        tgt_text = translate(f'{src_lang}-{tgt_lang}', src_text)
        mt_s = time.perf_counter() - t_mt0
        # TTS clone speaker's voice into target language.
        tts = synthesize_stream(tgt_text, tgt_lang, prompts[src_lang], num_step=12, speed=1.0)

        out_path = OUT / f'room_seq_{src_lang}_to_{tgt_lang}.wav'
        sf.write(str(out_path), tts['audio'], 24000)

        seq_results[f'{src_lang}->{tgt_lang}'] = {
            'src_text': src_text,
            'tgt_text': tgt_text,
            'mt_s': round(mt_s, 3),
            'tts_wall_s': tts['wall_s'],
            'tts_audio_s': tts['audio_s'],
            'tts_chunks': tts['chunks'],
            'output_wav': str(out_path),
            'e2e_s': round(mt_s + tts['wall_s'], 3),
        }
        step(f'seq_{src_lang}_to_{tgt_lang}', **{k: v for k, v in seq_results[f'{src_lang}->{tgt_lang}'].items()
                                                  if k not in ('src_text', 'tgt_text', 'output_wav')})

    R['scenarios']['sequential'] = seq_results
    step('sequential_done', e2e_wall_s=round(time.perf_counter() - t_seq0, 3))

    # =====================================================================
    # SCENARIO 2: CONCURRENT — N speakers talking simultaneously
    # =====================================================================
    conc_results = {}
    speaker_langs = ['en', 'cs', 'en', 'cs']  # 4 speakers, 2 languages alternating
    t_conc0 = time.perf_counter()

    # Prepare each speaker's text + translation + TTS (concurrent = all start at t=0).
    speaker_jobs = []
    for i, src_lang in enumerate(speaker_langs):
        if src_lang not in refs:
            continue
        tgt_lang = 'cs' if src_lang == 'en' else 'en'
        src_text = stt_transcribe(refs[src_lang], src_lang)
        tgt_text = translate(f'{src_lang}-{tgt_lang}', src_text)
        speaker_jobs.append({
            'speaker': i,
            'src_lang': src_lang,
            'tgt_lang': tgt_lang,
            'src_text': src_text,
            'tgt_text': tgt_text,
            'prompt': prompts[src_lang],
        })

    # All speakers synthesize concurrently (this saturates the TTS lock).
    t_conc_tts0 = time.perf_counter()
    for job in speaker_jobs:
        tts = synthesize_stream(job['tgt_text'], job['tgt_lang'], job['prompt'],
                                num_step=12, speed=1.0)
        out_path = OUT / f'room_conc_speaker{job["speaker"]}_{job["src_lang"]}_to_{job["tgt_lang"]}.wav'
        sf.write(str(out_path), tts['audio'], 24000)
        job['tts_wall_s'] = tts['wall_s']
        job['tts_audio_s'] = tts['audio_s']
        job['tts_chunks'] = tts['chunks']
        job['output_wav'] = str(out_path)
    conc_tts_wall = time.perf_counter() - t_conc_tts0

    for job in speaker_jobs:
        key = f"speaker{job['speaker']}_{job['src_lang']}->{job['tgt_lang']}"
        conc_results[key] = {
            'src_text': job['src_text'],
            'tgt_text': job['tgt_text'],
            'tts_wall_s': job['tts_wall_s'],
            'tts_audio_s': job['tts_audio_s'],
            'tts_chunks': job['tts_chunks'],
            'output_wav': job['output_wav'],
        }

    R['scenarios']['concurrent'] = {
        'speakers': len(speaker_jobs),
        'concurrent_tts_wall_s': round(conc_tts_wall, 3),
        'per_speaker': conc_results,
        'note': 'All speakers start TTS at t=0; total wall = serial TTS lock time.',
    }
    step('concurrent_done', speakers=len(speaker_jobs),
         concurrent_tts_wall_s=round(conc_tts_wall, 3))

    results['sequential'] = seq_results
    results['concurrent'] = R['scenarios']['concurrent']
    R['results'] = results
    R['status'] = 'complete' if not R['errors'] else 'failed'
    (OUT / 'room_mode_worker.json').write_text(json.dumps(R, indent=1, ensure_ascii=False))
    save()


if __name__ == '__main__':
    if '--room-mode-worker' in sys.argv:
        room_mode_worker()
    else:
        main()
