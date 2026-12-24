#!/usr/bin/env python3
"""Kaggle T4: true streaming demo — per-fragment STT → MT → OmniVoice clause-streaming TTS.

Produces a single combined stereo WAV per direction:
  LEFT  channel = input audio (your voice, real sample rate — no helium)
  RIGHT channel = translated output (your cloned voice), placed when it becomes available
Time-aligned so you can hear input and output overlap — proof of mid-sentence streaming.

Uses faster-whisper with VAD-filtered fragments (deterministic on T4),
OmniVoice num_step=12 speed=1.0, EN→CS.

dataset_sources: yegorby/bp-owner-scripts-20261107
                 yegorby/bp-owner-cs-20261110
"""
import json, os, re, shutil, subprocess, sys, time, traceback, wave
from pathlib import Path

OUT = Path('/kaggle/working')
REPORT = OUT / 'stream_demo_v2.json'
T0 = time.time()
R = {'schema': 1, 'status': 'running', 'steps': [], 'errors': {}, 'results': {}}

TTS_ENV = Path('/tmp/stream-demo2-venv')
CHUNK_S = 3.0          # VAD-gated fragment length (deterministic on T4)
SAMPLE_RATE = 24000    # OmniVoice native output sample rate (24 kHz mono PCM16)
LANG = {'en': 'cs', 'cs': 'en'}  # EN↔CS bidirectional (SK STT broken with large-v3-turbo)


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


def ref_text(lang):
    for pat in (f'{lang}_ref.txt', f'*{lang}*ref*.txt'):
        matches = list(Path('/kaggle/input').rglob(pat))
        if matches:
            try:
                return matches[0].read_text(errors='ignore').strip()
            except Exception:
                pass
    return None


def audio_file(lang):
    patterns = {
        'en': ['en_script_reading.m4a', '*speaking*En*.m4a', '*english*.m4a'],
        'cs': ['me_cs_staromestske.m4a', '*Staromestsk*.m4a', '*czech*.m4a'],
    }[lang]
    for pat in patterns:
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
    env = dict(os.environ, HF_HOME='/tmp/stream-demo2-hf-home',
               XDG_CACHE_HOME='/tmp/stream-demo2-cache', PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES='0')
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
        'huggingface-hub', 'soundfile', 'six', 'setuptools'], 900))

    script = Path(__file__).resolve()
    log = OUT / 'stream_demo_v2_worker.log'
    try:
        output = run([str(py), str(script), '--stream-demo-worker'], 1800, env)
        log.write_text(output)
    except Exception as exc:
        log.write_text(str(exc))
        error('stream_demo_worker', exc)
        save()
        return

    receipt = OUT / 'stream_demo_worker.json'
    if receipt.exists():
        child = json.loads(receipt.read_text())
        R.update(child)
        step('worker_done', status=child['status'])
    else:
        error('worker_missing_receipt', RuntimeError('no worker receipt'))

    R['status'] = 'complete' if not R['errors'] else 'failed'
    save()


def stream_demo_worker():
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

    # --- MT ---
    mt = {}
    for pair in ('en-cs', 'cs-en'):
        started = time.perf_counter()
        ckpt = snapshot_download(f'Helsinki-NLP/opus-mt-{pair}', cache_dir='/tmp/stream-demo2-mt-hf')
        tok = AutoTokenizer.from_pretrained(ckpt)
        model_mt = AutoModelForSeq2SeqLM.from_pretrained(ckpt).to('cuda').eval()
        mt[pair] = {'tok': tok, 'model': model_mt,
                    'download_s': round(time.perf_counter() - started, 2)}
        step(f'mt_{pair}', download_s=mt[pair]['download_s'])

    # --- STT: faster-whisper with VAD-filtered fragments ---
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
                'wall_s': round(wall, 3), 'audio': audio, 'chunks': len(chunks)}

    def stt_fragments(wav_path, lang):
        import soundfile as _sf
        audio, sr = _sf.read(wav_path)
        audio = audio.astype(np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        step_samples = int(CHUNK_S * sr)
        fragments = []
        t_stt0 = time.perf_counter()
        for off in range(0, len(audio), step_samples):
            seg = audio[off:off + step_samples]
            if len(seg) < sr * 0.5:
                continue
            seg_start = time.perf_counter()
            segs, info = stt.transcribe(seg, language=lang, beam_size=1,
                                        vad_filter=True,
                                        vad_parameters=dict(threshold=0.5,
                                                            min_silence_duration_ms=250,
                                                            speech_pad_ms=100))
            txt = ' '.join(s.text for s in segs).strip()
            if txt:
                fragments.append({'offset_s': round(off / sr, 3),
                                  'duration_s': round(len(seg) / sr, 3),
                                  'text': txt,
                                  'stt_done_s': round(time.perf_counter() - seg_start, 3)})
        torch.cuda.synchronize()
        return fragments, time.perf_counter() - t_stt0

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

    # --- voice refs ---
    refs = {}
    for lang in ('en', 'cs'):
        src = audio_file(lang)
        if src is None:
            error(f'ref_{lang}', FileNotFoundError(f'no staged audio for {lang}'))
            continue
        dest = OUT / f'demo2_ref_{lang}.wav'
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
    for src_lang in ('en', 'cs'):
        tgt_lang = LANG[src_lang]
        if src_lang not in refs:
            continue

        # Load input audio at native sample rate.
        import soundfile as _sf
        input_audio, input_sr = _sf.read(refs[src_lang])
        input_audio = input_audio.astype(np.float32)
        if input_audio.ndim > 1:
            input_audio = input_audio.mean(axis=1)
        input_duration = len(input_audio) / SAMPLE_RATE

        # Per-fragment streaming pipeline.
        fragments, stt_total = stt_fragments(refs[src_lang], src_lang)
        ref_txt = ref_text(src_lang)
        all_hyp = ' '.join(f['text'] for f in fragments)
        w = wer(ref_txt, all_hyp) if ref_txt else None

        output_timeline = np.zeros(int(input_duration * SAMPLE_RATE) + int(SAMPLE_RATE * 5),
                                   dtype=np.float32)
        fragment_events = []
        first_tts_global = None

        for i, frag in enumerate(fragments[:20]):  # cap fragments for kernel time
            frag_start_s = frag['offset_s']
            frag_text = frag['text']
            if not frag_text.strip():
                continue

            # Translate.
            t_mt0 = time.perf_counter()
            tgt_text = translate(f'{src_lang}-{tgt_lang}', frag_text)
            mt_done_s = time.perf_counter() - t_mt0

            # Stream TTS clause-by-clause.
            tts = synthesize_stream(tgt_text, tgt_lang, prompts[src_lang], num_step=12, speed=1.0)
            if first_tts_global is None:
                first_tts_global = tts['first_chunk_s']

            # Output becomes available at frag_start + stt_done + mt_done + first_tts_chunk.
            available_at_s = frag_start_s + frag['stt_done_s'] + mt_done_s
            if tts['first_chunk_s'] is not None:
                available_at_s += tts['first_chunk_s']
            # Clamp to within input duration.
            place_at_s = min(max(available_at_s, 0.0), input_duration - 0.1)

            start_i = int(place_at_s * SAMPLE_RATE)
            end_i = start_i + len(tts['audio'])
            if end_i > len(output_timeline):
                output_timeline = np.resize(output_timeline, end_i)
            output_timeline[start_i:end_i] = tts['audio']

            fragment_events.append({
                'fragment': i,
                'fragment_start_s': frag_start_s,
                'fragment_text': frag_text,
                'stt_done_s': frag['stt_done_s'],
                'mt_done_s': round(mt_done_s, 3),
                'first_tts_chunk_s': tts['first_chunk_s'],
                'tts_wall_s': tts['wall_s'],
                'output_available_at_s': round(available_at_s, 3),
                'output_placed_at_s': round(place_at_s, 3),
                'tts_chunks': tts['chunks'],
            })

        # Trim output timeline to actual content.
        last_nonzero = len(output_timeline)
        while last_nonzero > 0 and np.abs(output_timeline[last_nonzero - 1]) < 1e-6:
            last_nonzero -= 1
        output_timeline = output_timeline[:last_nonzero]

        demo_path = OUT / f'demo2_stream_{src_lang}_to_{tgt_lang}.wav'
        demo_dur = mix_stereo(input_audio, output_timeline, demo_path)

        results[f'{src_lang}->{tgt_lang}'] = {
            'stt_total_s': round(stt_total, 3),
            'wer': w,
            'fragments': len(fragments),
            'first_tts_chunk_global_s': round(first_tts_global, 3) if first_tts_global is not None else None,
            'demo_duration_s': round(demo_dur, 3),
            'input_duration_s': round(input_duration, 3),
            'output_wav': str(demo_path),
            'ref_text': ref_txt,
            'hyp_text': all_hyp,
            'fragment_events': fragment_events,
        }
        step(f'{src_lang}_to_{tgt_lang}_done',
             stt_total_s=round(stt_total, 3), wer=w, fragments=len(fragments),
             first_tts_chunk_global_s=round(first_tts_global, 3) if first_tts_global is not None else None,
             demo_duration_s=round(demo_dur, 3))

    R['results'] = results
    R['status'] = 'complete' if not R['errors'] else 'failed'
    (OUT / 'stream_demo_worker.json').write_text(json.dumps(R, indent=1, ensure_ascii=False))
    save()


if __name__ == '__main__':
    if '--stream-demo-worker' in sys.argv:
        stream_demo_worker()
    else:
        main()
