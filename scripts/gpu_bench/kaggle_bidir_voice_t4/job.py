#!/usr/bin/env python3
"""Light bidirectional en<->cs voice test on Kaggle T4.

EN direction: en_script_reading.m4a -> faster-whisper STT (WER vs en_ref.txt)
              -> opus-mt en->cs -> XTTS-v2 CS clone (EN voice ref) -> cs_out.wav
CS direction: me_cs_staromestske.m4a -> faster-whisper STT
              -> opus-mt cs->en -> XTTS-v2 EN clone (CS voice ref) -> en_out.wav

Writes /kaggle/working/bidir_voice.json + synthesized WAVs for voice-quality grading.

dataset_sources: yegorby/bp-owner-scripts-20261107
                 yegorby/bp-owner-cs-20261110
"""
import json, os, shutil, subprocess, sys, time, traceback, wave
from pathlib import Path

OUT = Path('/kaggle/working')
REPORT = OUT / 'bidir_voice.json'
T0 = time.time()
R = {'schema': 1, 'status': 'running', 'steps': [], 'errors': {}, 'tts': {}, 'stt': {}, 'mt': {}, 'audio': {}}

ENV_LANGS = ('en', 'cs')
TTS_ENV = Path('/tmp/bidir-tts-venv')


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
    return ''.join(c for c in text.lower()
                   if not __import__('unicodedata').category(c).startswith('P')).split()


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
    """Read the staged reference transcript if present."""
    for pat in (f'{lang}_ref.txt', f'*{lang}*ref*.txt', f'*{lang}*.txt'):
        matches = list(Path('/kaggle/input').rglob(pat))
        if matches:
            try:
                return matches[0].read_text(errors='ignore').strip()
            except Exception:
                pass
    return None


def audio_file(lang):
    """Find the staged m4a/wav source audio for a language."""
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
    env = dict(os.environ, COQUI_TOS_AGREED='1', HF_HOME='/tmp/bidir-hf-home',
               XDG_CACHE_HOME='/tmp/bidir-cache', PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES='0')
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
        'huggingface-hub', 'soundfile', 'sentencepiece', 'six', 'setuptools'], 900))

    script = Path(__file__).resolve()
    log = OUT / 'bidir_worker.log'
    try:
        output = run([str(py), str(script), '--bidir-worker'], 1800, env)
        log.write_text(output)
    except Exception as exc:
        log.write_text(str(exc))
        error('bidir_worker', exc)
        save()
        return

    receipt = OUT / 'bidir_worker.json'
    if receipt.exists():
        child = json.loads(receipt.read_text())
        R.update(child)
        step('worker_done', status=child['status'])
    else:
        error('worker_missing_receipt', RuntimeError('no worker receipt'))

    R['status'] = 'complete' if not R['errors'] else 'failed'
    save()


def bidir_worker():
    import torch
    import soundfile as sf
    from huggingface_hub import snapshot_download
    from faster_whisper import WhisperModel
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    torch.cuda.synchronize()
    R['infrastructure'] = {'device': torch.cuda.get_device_name(0),
                           'torch_cuda': torch.version.cuda,
                           'python': sys.version}

    # TOS predicate.
    try:
        from TTS.utils.manage import ModelManager
        R['tos'] = {'env': os.environ.get('COQUI_TOS_AGREED'),
                    'predicate': ModelManager.tos_agreed(
                        {'tos_required': True}, Path('/tmp/bidir-tos-probe'))}
    except Exception as exc:
        error('tos_predicate', exc)

    # --- XTTS-v2 checkpoint ---
    started = time.perf_counter()
    xtts_ckpt = snapshot_download('coqui/XTTS-v2', cache_dir='/tmp/bidir-xtts-hf',
                                  allow_patterns=['config.json', 'model.pth', 'vocab.json',
                                                  'speakers_xtts.pth'])
    R['download_s'] = round(time.perf_counter() - started, 2)
    R['checkpoint_languages'] = None
    config = XttsConfig(); config.load_json(str(Path(xtts_ckpt) / 'config.json'))
    R['checkpoint_languages'] = config.languages
    torch.cuda.synchronize()
    started = time.perf_counter()
    xtts = Xtts.init_from_config(config)
    xtts.load_checkpoint(config, checkpoint_dir=xtts_ckpt, use_deepspeed=False)
    xtts.cuda().eval()
    torch.cuda.synchronize()
    R['model_load_s'] = round(time.perf_counter() - started, 2)
    step('xtts_loaded', model_load_s=R['model_load_s'])

    # --- MT models (opus-mt via transformers, CUDA) ---
    mt = {}
    for pair in ('en-cs', 'cs-en'):
        started = time.perf_counter()
        ckpt = snapshot_download(f'Helsinki-NLP/opus-mt-{pair}', cache_dir='/tmp/bidir-mt-hf')
        tok = AutoTokenizer.from_pretrained(ckpt)
        model = AutoModelForSeq2SeqLM.from_pretrained(ckpt).to('cuda').eval()
        mt[pair] = {'tok': tok, 'model': model, 'path': ckpt,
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
    XTTS_MAX_CHARS = 120  # XTTS hard cap is 400 tokens; tokens ~= chars, keep chunks small

    def split_sentences(text: str):
        import re
        text = text.strip()
        if not text:
            return ['']
        parts = re.split(r'(?<=[.!?])\s+', text)
        chunks, cur = [], ''
        for p in parts:
            trial = (cur + ' ' + p).strip() if cur else p
            if len(trial) <= XTTS_MAX_CHARS:
                cur = trial
            else:
                if cur:
                    chunks.append(cur)
                if len(p) > XTTS_MAX_CHARS:
                    words = p.split()
                    wcur = ''
                    for w in words:
                        trial_w = (wcur + ' ' + w).strip() if wcur else w
                        if len(trial_w) <= XTTS_MAX_CHARS:
                            wcur = trial_w
                        else:
                            if wcur:
                                chunks.append(wcur)
                            wcur = w
                    if wcur:
                        cur = wcur
                else:
                    cur = p
        if cur:
            chunks.append(cur)
        return chunks or [text]

    def synthesize(lang, text, ref_wav, out_path):
        import torch as _torch
        started = time.perf_counter()
        latent, embedding = xtts.get_conditioning_latents(audio_path=[ref_wav])
        _torch.cuda.synchronize()
        cond_s = time.perf_counter() - started
        chunks = split_sentences(text)
        all_audio = []
        started = time.perf_counter()
        with _torch.inference_mode():
            for ch in chunks:
                out = xtts.inference(ch, lang, latent, embedding)
                a = out['wav'] if isinstance(out, dict) else out
                if isinstance(a, _torch.Tensor):
                    a = a.detach().cpu().numpy().reshape(-1)
                all_audio.append(a)
        _torch.cuda.synchronize()
        wall = time.perf_counter() - started
        import numpy as _np
        audio = _np.concatenate(all_audio) if all_audio else _np.zeros(0, dtype=_np.float32)
        audio_s = len(audio) / 24000
        sf.write(str(out_path), audio, 24000)
        return {'cond_s': round(cond_s, 3), 'wall_s': round(wall, 3),
                'audio_s': round(audio_s, 3), 'rtf': round(wall / audio_s, 4) if audio_s else None,
                'peak_gpu_mb': round(_torch.cuda.max_memory_allocated() / 1024 ** 2, 1),
                'output_wav': str(out_path),
                'chunks': len(chunks)}

    # --- voice refs (convert staged m4a -> 16k mono WAV) ---
    refs = {}
    for lang in ENV_LANGS:
        src = audio_file(lang)
        if src is None:
            error(f'ref_{lang}', FileNotFoundError(f'no staged audio for {lang}'))
            continue
        dest = OUT / f'bidir_ref_{lang}.wav'
        dur = to_wav(src, dest)
        refs[lang] = str(dest)
        R['audio'][f'ref_{lang}'] = {'source': str(src), 'duration_s': round(dur, 2), 'wav': str(dest)}
        step(f'ref_{lang}', source=str(src), duration=round(dur, 2))

    results = {}

    # --- Direction EN -> CS ---
    if 'en' in refs:
        started = time.perf_counter()
        segments, info = stt.transcribe(refs['en'], language='en', beam_size=1)
        stt_text = ' '.join(s.text for s in segments)
        torch.cuda.synchronize()
        stt_s = time.perf_counter() - started
        ref_txt = ref_text('en')
        w = wer(ref_txt, stt_text) if ref_txt else None
        R['stt']['en'] = {'stt_s': round(stt_s, 3), 'wer': w,
                          'ref_text': ref_txt, 'hyp_text': stt_text}
        step('stt_en', stt_s=round(stt_s, 3), wer=w)

        started = time.perf_counter()
        cs_text = translate('en-cs', stt_text)
        torch.cuda.synchronize()
        mt_s = time.perf_counter() - started
        R['mt']['en-cs'] = {'mt_s': round(mt_s, 3), 'text': cs_text}
        step('mt_en_cs', mt_s=round(mt_s, 3))

        tts = synthesize('cs', cs_text, refs['en'], OUT / 'bidir_en_to_cs.wav')
        R['tts']['en->cs'] = tts
        results['en->cs'] = {'stt_s': round(stt_s, 3), 'wer': w,
                             'mt_s': round(mt_s, 3), 'mt_text': cs_text,
                             'e2e_s': round(stt_s + mt_s + tts['wall_s'], 3), **tts}
        step('en_to_cs_done', **results['en->cs'])

    # --- Direction CS -> EN ---
    if 'cs' in refs:
        started = time.perf_counter()
        segments, info = stt.transcribe(refs['cs'], language='cs', beam_size=1)
        stt_text = ' '.join(s.text for s in segments)
        torch.cuda.synchronize()
        stt_s = time.perf_counter() - started
        ref_txt = ref_text('cs')
        w = wer(ref_txt, stt_text) if ref_txt else None
        R['stt']['cs'] = {'stt_s': round(stt_s, 3), 'wer': w,
                          'ref_text': ref_txt, 'hyp_text': stt_text}
        step('stt_cs', stt_s=round(stt_s, 3), wer=w)

        started = time.perf_counter()
        en_text = translate('cs-en', stt_text)
        torch.cuda.synchronize()
        mt_s = time.perf_counter() - started
        R['mt']['cs-en'] = {'mt_s': round(mt_s, 3), 'text': en_text}
        step('mt_cs_en', mt_s=round(mt_s, 3))

        tts = synthesize('en', en_text, refs['cs'], OUT / 'bidir_cs_to_en.wav')
        R['tts']['cs->en'] = tts
        results['cs->en'] = {'stt_s': round(stt_s, 3), 'wer': w,
                             'mt_s': round(mt_s, 3), 'mt_text': en_text,
                             'e2e_s': round(stt_s + mt_s + tts['wall_s'], 3), **tts}
        step('cs_to_en_done', **results['cs->en'])

    R['results'] = results
    R['status'] = 'complete' if not R['errors'] else 'failed'
    (OUT / 'bidir_worker.json').write_text(json.dumps(R, indent=1, ensure_ascii=False))
    save()


if __name__ == '__main__':
    if '--bidir-worker' in sys.argv:
        bidir_worker()
    else:
        main()
