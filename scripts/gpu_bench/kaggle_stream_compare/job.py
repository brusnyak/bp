#!/usr/bin/env python3
"""Kaggle T4: streaming STT -> MT -> TTS comparison, OmniVoice vs XTTS.

Measures time-to-first-audio per audio fragment (near-real-time path),
not whole-file transcription. Two TTS engines:
- OmniVoice (streaming, clause-level chunks, zero-shot clone)
- XTTS v2 (non-streaming, sentence-chunked, 400-token cap)

Writes /kaggle/working/stream_compare.json + per-engine output WAVs.

dataset_sources: yegorby/bp-owner-scripts-20261107
                 yegorby/bp-owner-cs-20261110
"""
import json, os, re, shlex, shutil, subprocess, sys, time, traceback, wave
from pathlib import Path

OUT = Path('/kaggle/working')
REPORT = OUT / 'stream_compare.json'
T0 = time.time()
R = {'schema': 1, 'status': 'running', 'steps': [], 'errors': {}, 'engines': {}}

TTS_ENV = Path('/tmp/stream-tts-venv')
LANG = {'en': 'cs', 'cs': 'en'}  # bidirectional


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
        'cs': ['me_cs_staromestske.m4a', '*Staromestsk*.m4a', '*slovak*.m4a'],
    }[lang]
    for pat in patterns:
        matches = list(Path('/kaggle/input').rglob(pat))
        if matches:
            return matches[0]
    return None


def to_wav(src, dest):
    run(['ffmpeg', '-y', '-v', 'error', '-i', str(src), '-ac', '1', '-ar', '16000', str(dest)], 120)
    with wave.open(str(dest)) as w:
        duration = w.getnframes() / w.getframerate()
    return duration


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, COQUI_TOS_AGREED='1', HF_HOME='/tmp/stream-hf-home',
               XDG_CACHE_HOME='/tmp/stream-cache', PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES='0')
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
    step('coqui_install', output=run([uv, 'pip', 'install', '--python', str(py),
        'coqui-tts==0.28.0', 'transformers>=4.57,<5', 'faster-whisper',
        'ctranslate2', 'sentencepiece', 'huggingface-hub', 'soundfile', 'six', 'setuptools'], 900))
    step('omnivoice_install', output=run([uv, 'pip', 'install', '--python', str(py),
        'omnivoice'], 900))

    script = Path(__file__).resolve()
    log = OUT / 'stream_worker.log'
    try:
        output = run([str(py), str(script), '--stream-worker'], 1800, env)
        log.write_text(output)
    except Exception as exc:
        log.write_text(str(exc))
        error('stream_worker', exc)
        save()
        return

    receipt = OUT / 'stream_worker.json'
    if receipt.exists():
        child = json.loads(receipt.read_text())
        R.update(child)
        step('worker_done', status=child['status'])
    else:
        error('worker_missing_receipt', RuntimeError('no worker receipt'))

    R['status'] = 'complete' if not R['errors'] else 'failed'
    save()


def stream_worker():
    import torch
    import numpy as np
    import soundfile as sf
    from huggingface_hub import snapshot_download
    from faster_whisper import WhisperModel
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts
    try:
        from omnivoice import OmniVoice
        OMNIVOICE_OK = True
    except Exception as exc:
        OMNIVOICE_OK = False
        OMNIVOICE_ERR = exc

    torch.cuda.synchronize()
    R['infrastructure'] = {'device': torch.cuda.get_device_name(0),
                           'torch_cuda': torch.version.cuda,
                           'python': sys.version}

    # TOS predicate.
    try:
        from TTS.utils.manage import ModelManager
        R['tos'] = {'env': os.environ.get('COQUI_TOS_AGREED'),
                    'predicate': ModelManager.tos_agreed(
                        {'tos_required': True}, Path('/tmp/stream-tos-probe'))}
    except Exception as exc:
        error('tos_predicate', exc)

    # --- XTTS-v2 checkpoint ---
    started = time.perf_counter()
    xtts_ckpt = snapshot_download('coqui/XTTS-v2', cache_dir='/tmp/stream-xtts-hf',
                                  allow_patterns=['config.json', 'model.pth', 'vocab.json',
                                                  'speakers_xtts.pth'])
    R['download_s'] = round(time.perf_counter() - started, 2)
    config = XttsConfig(); config.load_json(str(Path(xtts_ckpt) / 'config.json'))
    R['xtts_languages'] = config.languages
    torch.cuda.synchronize()
    started = time.perf_counter()
    xtts = Xtts.init_from_config(config)
    xtts.load_checkpoint(config, checkpoint_dir=xtts_ckpt, use_deepspeed=False)
    xtts.cuda().eval()
    torch.cuda.synchronize()
    R['xtts_load_s'] = round(time.perf_counter() - started, 2)
    step('xtts_loaded', load_s=R['xtts_load_s'])

    # --- OmniVoice (self-contained, no backend import) ---
    omni_model = None
    if OMNIVOICE_OK:
        try:
            from omnivoice import OmniVoice
            import torch as _torch
            started = time.perf_counter()
            omni_model = OmniVoice.from_pretrained(
                'k2-fsa/OmniVoice', device_map='cuda',
                dtype=_torch.float16)
            _torch.cuda.synchronize()
            R['omni_load_s'] = round(time.perf_counter() - started, 2)
            step('omni_loaded', load_s=R['omni_load_s'])
        except Exception as exc:
            error('omni_load', exc)
    else:
        R['omni_error'] = f'{type(OMNIVOICE_ERR).__name__}: {OMNIVOICE_ERR}'

    def omni_prepare_voice(ref_wav_path):
        import os
        sidecar = os.path.splitext(ref_wav_path)[0] + '.txt'
        ref_txt = open(sidecar, encoding='utf-8').read().strip() if os.path.exists(sidecar) else None
        return omni_model.create_voice_clone_prompt(ref_wav_path, ref_txt), ref_txt

    def omni_synthesize_stream(text, lang, ref_wav_path, num_step=12, speed=1.0):
        prompt, _ = omni_prepare_voice(ref_wav_path)
        import re
        parts = re.split(r'(?<=[.!?;:,])\s+', text.strip())
        phrases = [p.strip() for p in parts if p.strip()]
        for phrase in phrases:
            out = omni_model.generate(
                text=phrase, language=lang, voice_clone_prompt=prompt,
                num_step=num_step, speed=speed)
            wav = out[0] if isinstance(out, (list, tuple)) else out
            wav = np.asarray(wav, dtype=np.float32).squeeze()
            if wav.size and wav.max() > 1.0:
                wav = wav / wav.max()
            yield wav


    def omni_synthesize(text, lang, ref_wav_path, num_step=12, speed=1.0):
        chunks = list(omni_synthesize_stream(text, lang, ref_wav_path, num_step, speed))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


    # --- MT models ---
    mt = {}
    for pair in ('en-cs', 'cs-en'):
        started = time.perf_counter()
        ckpt = snapshot_download(f'Helsinki-NLP/opus-mt-{pair}', cache_dir='/tmp/stream-mt-hf')
        tok = AutoTokenizer.from_pretrained(ckpt)
        model = AutoModelForSeq2SeqLM.from_pretrained(ckpt).to('cuda').eval()
        mt[pair] = {'tok': tok, 'model': model, 'download_s': round(time.perf_counter() - started, 2)}
        step(f'mt_{pair}', download_s=mt[pair]['download_s'])

    # --- STT (faster-whisper, streaming-friendly) ---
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

    # --- voice refs ---
    refs = {}
    for lang in ('en', 'cs'):
        src = audio_file(lang)
        if src is None:
            error(f'ref_{lang}', FileNotFoundError(f'no staged audio for {lang}'))
            continue
        dest = OUT / f'stream_ref_{lang}.wav'
        dur = to_wav(src, dest)
        refs[lang] = str(dest)
        R.setdefault('audio', {})[f'ref_{lang}'] = {'source': str(src),
                                                    'duration_s': round(dur, 2), 'wav': str(dest)}
        step(f'ref_{lang}', source=str(src), duration=round(dur, 2))

    results = {}
    for src_lang in ('en', 'cs'):
        tgt_lang = LANG[src_lang]
        engine_results = {}

        # --- STT: per-fragment (VAD-like) transcription ---
        # Transcribe in 3s overlapping chunks to simulate streaming fragments.
        wav_path = refs[src_lang]
        import soundfile as _sf
        audio, sr = _sf.read(wav_path)
        audio = audio.astype(np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        chunk_s = 3.0
        step_samples = int(chunk_s * sr)
        fragments = []
        t_stt0 = time.perf_counter()
        for off in range(0, len(audio), step_samples):
            seg = audio[off:off + step_samples]
            if len(seg) < sr * 0.5:
                continue
            seg_start = time.perf_counter()
            segs, info = stt.transcribe(seg, language=src_lang, beam_size=1,
                                        vad_filter=True, vad_parameters=dict(
                                            threshold=0.5, min_silence_duration_ms=250,
                                            speech_pad_ms=100))
            txt = ' '.join(s.text for s in segs).strip()
            if txt:
                fragments.append({'offset_s': round(off / sr, 2),
                                  'text': txt,
                                  'stt_s': round(time.perf_counter() - seg_start, 3)})
        torch.cuda.synchronize()
        stt_total = time.perf_counter() - t_stt0
        ref_txt = ref_text(src_lang)
        all_hyp = ' '.join(f['text'] for f in fragments)
        w = wer(ref_txt, all_hyp) if ref_txt else None
        R.setdefault('stt', {})[src_lang] = {'stt_total_s': round(stt_total, 3),
                                             'wer': w, 'fragments': len(fragments),
                                             'ref_text': ref_txt, 'hyp_text': all_hyp}
        step(f'stt_{src_lang}', stt_total_s=round(stt_total, 3), wer=w,
             fragments=len(fragments))

        if omni_model is not None:
            o_first = None
            o_chunks = 0
            o_audio_parts = []
            o_start = time.perf_counter()
            for i, frag in enumerate(fragments[:12]):  # cap to first 12 fragments for time
                cs_text = translate(f'{src_lang}-{tgt_lang}', frag['text'])
                tts_t0 = time.perf_counter()
                first_chunk = None
                for phrase_wav in omni_synthesize_stream(cs_text, tgt_lang,
                                                           ref_wav_path=refs[src_lang]):
                    if first_chunk is None:
                        first_chunk = time.perf_counter() - tts_t0
                        if o_first is None:
                            o_first = first_chunk
                    o_chunks += 1
                    o_audio_parts.append(phrase_wav)
            o_wall = time.perf_counter() - o_start
            if o_audio_parts:
                o_audio = np.concatenate(o_audio_parts)
                o_path = OUT / f'stream_omni_{src_lang}_to_{tgt_lang}.wav'
                sf.write(str(o_path), o_audio, 24000)
            else:
                o_path = None
                o_audio = np.zeros(0, dtype=np.float32)
            engine_results['omnivoice'] = {
                'first_chunk_s': round(o_first, 3) if o_first is not None else None,
                'wall_s': round(o_wall, 3),
                'chunks': o_chunks,
                'audio_s': round(len(o_audio) / 24000, 3),
                'output_wav': str(o_path) if o_path else None,
                'fragments_tested': min(len(fragments), 12),
            }

        # --- XTTS (non-streaming, sentence-chunked) ---
        t_start = time.perf_counter()
        t_chunks = 0
        t_audio_parts = []
        t_first = None
        # Concatenate fragment text into sentences, chunk at ~120 chars (XTTS cap).
        full_text = ' '.join(f['text'] for f in fragments[:12])
        sentences = re.split(r'(?<=[.!?])\s+', full_text.strip())
        tts_t0 = time.perf_counter()
        for sent in sentences:
            if not sent.strip():
                continue
            # hard chunk at 120 chars
            words = sent.split()
            cur = ''
            for w in words:
                trial = (cur + ' ' + w).strip() if cur else w
                if len(trial) <= 120:
                    cur = trial
                else:
                    if cur:
                        tts_t_inner = time.perf_counter()
                        latent, embedding = xtts.get_conditioning_latents(
                            audio_path=[refs[src_lang]])
                        torch.cuda.synchronize()
                        out = xtts.inference(cur, tgt_lang, latent, embedding)
                        torch.cuda.synchronize()
                        if t_first is None:
                            t_first = time.perf_counter() - tts_t_inner
                        a = out['wav'] if isinstance(out, dict) else out
                        if isinstance(a, torch.Tensor):
                            a = a.detach().cpu().numpy().reshape(-1)
                        t_audio_parts.append(a)
                        t_chunks += 1
                    cur = w
            if cur:
                tts_t_inner = time.perf_counter()
                latent, embedding = xtts.get_conditioning_latents(
                    audio_path=[refs[src_lang]])
                torch.cuda.synchronize()
                out = xtts.inference(cur, tgt_lang, latent, embedding)
                torch.cuda.synchronize()
                if t_first is None:
                    t_first = time.perf_counter() - tts_t_inner
                a = out['wav'] if isinstance(out, dict) else out
                if isinstance(a, torch.Tensor):
                    a = a.detach().cpu().numpy().reshape(-1)
                t_audio_parts.append(a)
                t_chunks += 1
        t_wall = time.perf_counter() - tts_t0
        if t_audio_parts:
            t_audio = np.concatenate(t_audio_parts)
            t_path = OUT / f'stream_xtts_{src_lang}_to_{tgt_lang}.wav'
            sf.write(str(t_path), t_audio, 24000)
        else:
            t_path = None
            t_audio = np.zeros(0, dtype=np.float32)
        engine_results['xtts'] = {
            'first_chunk_s': round(t_first, 3) if t_first is not None else None,
            'wall_s': round(t_wall, 3),
            'chunks': t_chunks,
            'audio_s': round(len(t_audio) / 24000, 3),
            'output_wav': str(t_path) if t_path else None,
            'fragments_tested': min(len(fragments), 12),
        }

        results[f'{src_lang}->{tgt_lang}'] = {
            'stt_total_s': round(stt_total, 3),
            'wer': w,
            'fragments': len(fragments),
            'engines': engine_results,
        }
        step(f'{src_lang}_to_{tgt_lang}_done',
             **{k: v for k, v in results[f'{src_lang}->{tgt_lang}'].items()
                if k != 'engines'},
             engines={e: {kk: vv for kk, vv in v.items()
                          if kk != 'output_wav'} for e, v in engine_results.items()})

    R['results'] = results
    R['status'] = 'complete' if not R['errors'] else 'failed'
    (OUT / 'stream_worker.json').write_text(json.dumps(R, indent=1, ensure_ascii=False))
    save()


if __name__ == '__main__':
    if '--stream-worker' in sys.argv:
        stream_worker()
    else:
        main()
