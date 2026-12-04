#!/usr/bin/env python3
"""Light XTTS-v2 probe on Kaggle T4: does XTTS load and clone en<->cs with a real voice ref?

No SGLang-Omni, no miniforge, no Nemotron, no room server. Just coqui-tts + XTTS-v2:
install -> download checkpoint -> condition on real ref -> synthesize en and cs -> report
model_load_s, conditioning_s, rtf, first_audio_latency_s per direction.

Writes /kaggle/working/xtts_probe.json after every run.
dataset_sources: yegorby/bp-owner-scripts-20261107 (en_script_reading.m4a, sk_script_reading.m4a)
                 yegorby/bp-owner-cs-20261110 (me_cs_staromestske.m4a)
"""
import json, os, shutil, subprocess, sys, time, traceback, wave
from pathlib import Path

OUT = Path('/kaggle/working')
REPORT = OUT / 'xtts_probe.json'
T0 = time.time()
R = {'schema': 1, 'status': 'running', 'steps': [], 'errors': [], 'tts': {}}

TEXTS = {
    'en': 'Hello, this is a test of real-time speech translation from English to Czech.',
    'cs': 'Dobrý den, toto je test překladu řeči z angličtiny do češtiny v reálném čase.',
}
SUPPORTED = ('en', 'cs')
TTS_ENV = Path('/tmp/xtts-probe-venv')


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
    R['errors'].append(item)
    step('error', **item)


def run(cmd, timeout=900, env=None):
    p = subprocess.run([str(x) for x in cmd], stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=timeout, env=env)
    if p.returncode:
        raise RuntimeError(f'{cmd!r}: rc={p.returncode}\n{(p.stdout + p.stderr)[-6000:]}')
    return (p.stdout + p.stderr)[-6000:]


def ref_wav(lang):
    """Convert a real staged m4a ref to 16k mono WAV for XTTS conditioning."""
    patterns = {
        'en': ['en_script_reading.m4a', '*speaking*En*.m4a', '*english*.m4a'],
        'cs': ['me_cs_staromestske.m4a', '*Staromestsk*.m4a', '*slovak*.m4a'],
    }[lang]
    found = None
    for pat in patterns:
        matches = list(Path('/kaggle/input').rglob(pat))
        if matches:
            found = matches[0]
            break
    if found is None:
        raise FileNotFoundError(f'No {lang} ref m4a under /kaggle/input')
    dest = OUT / f'ref_{lang}.wav'
    run(['ffmpeg', '-y', '-v', 'error', '-i', str(found), '-ac', '1', '-ar', '16000', str(dest)], 120)
    with wave.open(str(dest)) as w:
        duration = w.getnframes() / w.getframerate()
    step('ref', lang=lang, source=str(found), duration=round(duration, 2))
    return str(dest)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, COQUI_TOS_AGREED='1', HF_HOME='/tmp/xtts-hf-home',
               XDG_CACHE_HOME='/tmp/xtts-cache', PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES='0')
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
    tts_python = TTS_ENV / 'bin/python'

    step('torch_install', output=run([uv, 'pip', 'install', '--python', str(tts_python),
        'torch==2.8.0', 'torchaudio==2.8.0', '--index-url',
        'https://download.pytorch.org/whl/cu128'], 900))
    step('coqui_install', output=run([uv, 'pip', 'install', '--python', str(tts_python),
        'coqui-tts==0.28.0', 'transformers>=4.57,<5', 'huggingface-hub', 'soundfile', 'six', 'setuptools'], 900))

    script = Path(__file__).resolve()
    log = OUT / 'xtts_probe_worker.log'
    try:
        output = run([str(tts_python), str(script), '--xtts-worker'], 1800, env)
        log.write_text(output)
    except Exception as exc:
        log.write_text(str(exc))
        error('xtts_worker', exc)
        save()
        return

    receipt = OUT / 'xtts_probe_worker.json'
    if receipt.exists():
        child = json.loads(receipt.read_text())
        R['tts'] = child['tts']
        R['xtts'] = child
        step('worker_done', status=child['status'])
    else:
        error('worker_missing_receipt', RuntimeError('no worker receipt'))

    R['status'] = 'complete' if not R['errors'] else 'failed'
    save()


def xtts_worker():
    """Runs in the isolated uv venv (Python 3.11)."""
    import torch
    import soundfile as sf
    from huggingface_hub import snapshot_download
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    tt = R.setdefault('tts', {})
    for lang in SUPPORTED:
        tt[lang] = {'status': 'running', 'text': TEXTS[lang], 'cases': {}}

    try:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required: refusing a CPU benchmark')
        R['infrastructure'] = {'device': torch.cuda.get_device_name(0),
                               'torch_cuda': torch.version.cuda,
                               'python': sys.version}

        # Verify TOS predicate without invoking the interactive prompt.
        try:
            from TTS.utils.manage import ModelManager
            R['tos'] = {'env': os.environ.get('COQUI_TOS_AGREED'),
                        'predicate': ModelManager.tos_agreed(
                            {'tos_required': True}, Path('/tmp/xtts-tos-probe-no-file'))}
        except Exception as exc:
            error('tos_predicate', exc)

        started = time.perf_counter()
        checkpoint = snapshot_download('coqui/XTTS-v2', cache_dir='/tmp/xtts-hf',
                                       allow_patterns=['config.json', 'model.pth', 'vocab.json',
                                                       'speakers_xtts.pth'])
        R['download_s'] = round(time.perf_counter() - started, 2)
        R['checkpoint_path'] = checkpoint

        config = XttsConfig()
        config.load_json(str(Path(checkpoint) / 'config.json'))
        R['checkpoint_languages'] = config.languages
        torch.cuda.synchronize()

        started = time.perf_counter()
        model = Xtts.init_from_config(config)
        model.load_checkpoint(config, checkpoint_dir=checkpoint, use_deepspeed=False)
        model.cuda().eval()
        torch.cuda.synchronize()
        R['model_load_s'] = round(time.perf_counter() - started, 2)
        step('model_loaded', model_load_s=R['model_load_s'])

        for lang in SUPPORTED:
            result = tt[lang]
            try:
                if lang not in config.languages:
                    raise ValueError(f'{lang} absent from checkpoint languages: {config.languages}')
                ref = ref_wav(lang)
                result['reference'] = ref
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.inference_mode():
                    latent, embedding = model.get_conditioning_latents(audio_path=[ref])
                torch.cuda.synchronize()
                result['conditioning_s'] = round(time.perf_counter() - started, 3)
                result['conditioning_cached'] = True

                started = time.perf_counter()
                with torch.inference_mode():
                    out = model.inference(TEXTS[lang], lang, latent, embedding)
                torch.cuda.synchronize()
                wall = time.perf_counter() - started
                audio = out['wav'] if isinstance(out, dict) else out
                if isinstance(audio, torch.Tensor):
                    audio = audio.detach().cpu().numpy().reshape(-1)
                audio_s = len(audio) / 24000
                if audio_s <= 0:
                    raise RuntimeError('Empty synthesis output')
                path = OUT / f'xtts_probe_{lang}.wav'
                sf.write(str(path), audio, 24000)
                result.update({'wall_s': round(wall, 3), 'audio_s': round(audio_s, 3),
                               'rtf': round(wall / audio_s, 4),
                               'first_audio_latency_s': round(wall, 3),
                               'peak_gpu_mb': round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1),
                               'output_wav': str(path), 'status': 'complete'})
                step(f'{lang}_done', **{k: result[k] for k in ('wall_s', 'audio_s', 'rtf', 'first_audio_latency_s')})
            except Exception as exc:
                error(f'{lang}/synthesize', exc)
                result['status'] = 'failed'
    except Exception as exc:
        error('model_setup', exc)
        for lang in SUPPORTED:
            tt.setdefault(lang, {'status': 'failed', 'reason': 'model setup failed'})

    R['status'] = 'complete' if not R['errors'] else 'failed'
    (OUT / 'xtts_probe_worker.json').write_text(json.dumps(R, indent=1, ensure_ascii=False))
    save()


if __name__ == '__main__':
    if '--xtts-worker' in sys.argv:
        xtts_worker()
    else:
        main()
