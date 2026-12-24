import logging
from backend.lag_trace import build_lag_trace, build_lag_trace_end
import sys
import asyncio
import threading
import json
import numpy as np
import base64
import io
import soundfile as sf
import time
import os
from typing import Dict, Any, Optional, Tuple, List, Callable
from fastapi import FastAPI, Depends, Request, WebSocket, WebSocketDisconnect, APIRouter, UploadFile, File, HTTPException # Import Depends, Request
from pydantic import BaseModel # Import Field
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials # Import security components
import uuid

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', stream=sys.stdout)
# Keep a rotating copy on disk so a live UI test can be reviewed afterwards (BP_LOG_FILE=0 disables). Texts are already
# redacted by _log_text, so the file holds timings and lengths, not speech content.
if os.environ.get("BP_LOG_FILE", "1") != "0":
    try:
        from logging.handlers import RotatingFileHandler
        _log_path = os.environ.get("BP_LOG_PATH", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "bp-server.log"))
        os.makedirs(os.path.dirname(_log_path), exist_ok=True)
        _fh = RotatingFileHandler(_log_path, maxBytes=3_000_000, backupCount=3, encoding="utf-8")
        _fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        logging.getLogger().addHandler(_fh)
    except OSError:
        pass  # read-only checkout: console logging only

from backend.tts.piper_tts import PiperTTS
try:
    from backend.tts.coqui_tts import CoquiTTS
except ImportError:
    # SANDBOX-NOTE (2026-09-28): see backend/tts/base.py -- Coqui TTS is optional
    # on machines without it (no Windows wheels). Capabilities endpoint below is
    # None-safe via getattr; TTS_ENGINES simply lacks "xtts".
    CoquiTTS = None
# Lite install has no torch: these engines import it at module level, so guard like CoquiTTS.
from backend.tts.base import TTS_ENGINES, HybridTTS, OmniVoiceTTS
try:
    from backend.mt.nllb_mt import NLLBMT
except ImportError:
    NLLBMT = None

# Security dependency for user authentication
security = HTTPBearer()

from backend.utils.auth import rate_limit

# Engine registry (T010) -- selection + licence gate + instantiation
from backend.registry import instantiate, select, license_ok, engines as reg_engines, target_tts_engine

from backend.utils.auth import GuestSession, session_from_token

async def get_current_session(credentials: HTTPAuthorizationCredentials = Depends(security)) -> GuestSession:
    return session_from_token(credentials.credentials)

# Removed explicit FFmpeg environment variable settings as soundfile is now used for audio I/O
# and torchaudio is no longer a core dependency for the pipeline.
# os.environ["TORCH_USE_LIBAV"] = "0"
# os.environ["TORCH_USE_EXTERNAL_FFMPEG"] = "1"
# logging.info("Backend: TORCH_USE_LIBAV set to 0. TORCH_USE_EXTERNAL_FFMPEG set to 1.")

from starlette.responses import JSONResponse
try:
    import torch  # optional: only for Tensor->numpy conversion of TTS output
except ImportError:
    torch = None
import webrtcvad # Re-enabled
from collections import deque
import websockets.exceptions # Explicitly import websockets.exceptions
from starlette.websockets import WebSocketState # Import WebSocketState

from backend.stt.faster_whisper_stt import FasterWhisperSTT
from backend import prosody as _prosody
from backend import room as _room
from backend.stt import guards as _stt_guards
from backend.stt.streaming_captions import SessionCaptioner, STREAMING_CAPTIONS_AVAILABLE  # T044
from backend.mt.ctranslate2_mt import CTranslate2MT
from backend.tts.piper_tts import PiperTTS
from backend.utils.audio_utils import load_audio, save_audio

# Router feature paths (config/ and cache/ are git-ignored, user-controlled).
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Router for FastAPI
router = APIRouter()

# Configuration
DEFAULT_STT_MODEL_SIZE = "base" # Default STT model size
DEFAULT_STT_ENGINE = os.environ.get("BP_STT_ENGINE", "faster_whisper")  # "mlx_whisper" on Apple Silicon (see backend/stt/mlx_whisper_stt.py)


def _effective_stt_engine(config: Dict[str, Any]) -> str:
    """Engine for this session. Checks explicit session config, then gateway config, then env default."""
    engine = config.get("stt_engine")
    if not engine:
        try:
            from backend.providers import load_gateway_config
            gw = load_gateway_config()
            stt_prov = (gw.get("provider") or {}).get("stt_provider")
            if stt_prov and stt_prov != "local_modular":
                engine = stt_prov
            else:
                engine = (gw.get("engines") or {}).get("stt_engine") or DEFAULT_STT_ENGINE
        except Exception:
            engine = DEFAULT_STT_ENGINE
    if engine in ("voxtral", "voxtral_vllm", "nemotron", "nemotron_streaming"):   # sources the model does not cover use Whisper (MLX on a Mac, faster-whisper elsewhere)
        if engine == "nemotron":
            from backend.stt.nemotron_stt import LANGUAGES as VOX_LANGS
        else:
            from backend.stt.voxtral_stt import LANGUAGES as VOX_LANGS
        src = str(config.get("source_lang", "en")).split("-")[0]
        engine = engine if src in VOX_LANGS or src == "auto" else ("mlx_whisper" if sys.platform == "darwin" else "faster_whisper")
    if engine == "mlx_whisper" and str(config.get("source_lang", "")).startswith("sk") and os.environ.get("BP_SK_STT_MODEL"):
        return "faster_whisper"
    return engine
DEFAULT_TTS_MODEL = "piper"
AUDIO_SAMPLE_RATE = 16000 # Standard sample rate for VAD and STT (Reverted to 16000 Hz for VAD/STT compatibility)
class _STTSegment:
    __slots__ = ("text", "start", "end")
    def __init__(self, text: str, start: float, end: float):
        self.text = text; self.start = start; self.end = end


# Machine-aware device selection so the pipeline runs anywhere
# (Mac M1 Pro MPS, NVIDIA CUDA, CPU-only Windows, Kaggle T4).
# Override via env: BP_DEVICE=cpu|cuda|mps|auto,
# BP_COMPUTE_TYPE=int8|float16|float32.
# "auto" self-verifies: probes torch for CUDA/MPS, falls back to cpu.
def _resolve_device() -> str:
    # faster-whisper uses CTranslate2, not Torch's MPS backend.
    requested = os.environ.get("BP_DEVICE", "auto").lower()
    if requested not in ("auto", "cpu", "cuda"):
        logging.warning("Unsupported CTranslate2 device %s; using CPU", requested)
        return "cpu"
    if requested == "cpu":
        return "cpu"
    try:
        import ctranslate2
        cuda_available = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        cuda_available = False
    if requested == "cuda" and not cuda_available:
        raise RuntimeError("BP_DEVICE=cuda requested but CTranslate2 cannot find a CUDA device")
    return "cuda" if cuda_available else "cpu"


BP_DEVICE = _resolve_device()
BP_COMPUTE_TYPE = os.environ.get("BP_COMPUTE_TYPE", "int8")
# CTranslate2 MT is CPU/CUDA only (no MPS); default cpu unless explicitly set.
BP_MT_DEVICE = os.environ.get("BP_MT_DEVICE", "cpu")


# Slovak-fine-tuned Whisper small (NaiveNeuron/whisper-small-sk, MIT) converted by scripts/convert_models.py.
SK_STT_LOCAL_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ct2_models", "whisper-small-sk")


def _pick_stt_model(source_lang: str, requested: str) -> str:
    """Pick the STT model for a given source language.

    SK source (SK→EN): whisper-small-sk is NOT a safe default — it produces
    Czech-like hallucinations (WER 0.25–0.32 > 0.2 quality gate, measured on
    bench/results 2026-11-02). Require an explicit quality tier via the
    BP_SK_STT_MODEL env var (e.g. kinit/whisper-large-v3-turbo-sk, ~6–13%
    WER per SloPal 2026, ~800 MB model). Falls back to whisper-small-sk only
    when the tier is not set, and the caller marks the direction experimental.

    EN source (EN→SK): requested size (base/small) is fine — English STT is
    accurate and fast.

    Order: BP_SK_STT_MODEL env var (model name or CT2 directory) >
           per-pack requested model > local fine-tuned small > small-sk.
    Set BP_SK_STT_MODEL=kinit/whisper-large-v3-turbo-sk for the quality tier.
    Faster-whisper downloads HF model names on first use; CT2 dirs must be
    converted with scripts/convert_models.py.
    """
    if source_lang.startswith("sk") and requested in ("base", "small", DEFAULT_STT_MODEL_SIZE):
        env = os.environ.get("BP_SK_STT_MODEL")
        if env:
            return env
        if os.path.exists(os.path.join(SK_STT_LOCAL_MODEL, "model.bin")):
            return SK_STT_LOCAL_MODEL
        return "small-sk"
    env = os.environ.get("BP_STT_MODEL")   # presets/*.env: e.g. large-v3-turbo on a GPU, small on a CPU
    if env and requested in ("base", "small", DEFAULT_STT_MODEL_SIZE):
        return env
    return requested

# VAD Configuration (matching BP xtts)
VAD_FRAME_DURATION = 20 # ms - BP xtts uses 20ms frames
VAD_AGGRESSIVENESS = 2 # Mode 2 (Balanced) - sensitive enough for quiet speech, still rejects noise
# Max open-segment bound (measured 2026-09-29): dense pause-free speech never trips
# SILENCE_TIMEOUT, so transcripts waited for teardown (~24s). Force-close every
# MAX_SEGMENT_S of continuous speech; next voiced frame opens a chained segment.
# This bounds the worst case, it is not the streaming mechanism (pauses + interim
# path give the real-time feel). 6s keeps typical sentences whole (MT quality)
# while capping dense-speech wait at ~7s incl. STT.
MAX_SEGMENT_S = 3.0
# MIN_SPEECH_DURATION removed - BP xtts doesn't filter by duration
SILENCE_TIMEOUT = 0.25 # seconds (reduced from 1.0s for better responsiveness)
# STT window for streaming chunk processing. Whisper needs sentence-level
# context (>= ~1.5s) for accurate transcription; 0.5s chunks produce
# fragmented, low-accuracy output (the "word at a time" effect). 2.0s keeps
# near-real-time feel while giving Whisper enough context for coherent phrases.
# VAD itself runs on 20ms frames; this window only gates STT input.
STREAMING_CHUNK_LENGTH = float(os.environ.get("BP_STREAMING_CHUNK_S", "2.0"))
# BP_STREAM_CHUNKS=0: pause segmentation only (the 2025-12 demo behaviour): a phrase is sent to the recogniser whole when the speaker pauses
# (SILENCE_TIMEOUT), never cut every STREAMING_CHUNK_LENGTH. Pair with BP_VAD_MAX_SEGMENT_S=15 (the demo's safety valve).
STREAM_CHUNKS = os.environ.get("BP_STREAM_CHUNKS", "1") != "0"

# Segmentation strategies the live page can pick per session (config_update "strategy"); env/pack defaults apply when the page sends none.
#   phrase  the 2025-12 demo: send a phrase to the recogniser whole when the speaker pauses (0.3 s) or after 15 s
#   clause  shorter units: pause of 0.2 s or a hard cap of 4 s, so continuous speech is cut into clauses, not 2 s windows
#   agree   growing buffer decoded every 0.7 s, words two decodes agree on are translated and voiced while the speaker talks
#   chunks  independent 2 s windows (the pre-2026-11-08 live route)
STRATEGIES = {
    "phrase": {"stream_chunks": False, "incremental": False, "vad_silence_timeout_s": 0.3, "vad_max_segment_s": 15.0},
    "clause": {"stream_chunks": False, "incremental": False, "vad_silence_timeout_s": 0.2, "vad_max_segment_s": 4.0},
    "agree":  {"stream_chunks": False, "incremental": True,  "vad_silence_timeout_s": 0.3, "vad_max_segment_s": 20.0},
    "chunks": {"stream_chunks": True,  "incremental": False, "vad_silence_timeout_s": 0.25, "vad_max_segment_s": 3.0},
    # agree + short fragments: voiced after 2-6 agreed words or 0.8 s (2026-11-08 Mac tuning: the only setting that passed the early-start test, 62%)
    "agree_short": {"stream_chunks": False, "incremental": True, "vad_silence_timeout_s": 0.3, "vad_max_segment_s": 20.0,
                    "incr_min_words": 2, "incr_max_words": 6, "incr_max_wait_s": 0.8},
}

def _apply_strategy(session_config: Dict[str, Any]) -> None:
    preset = STRATEGIES.get(session_config.get("strategy") or "")
    if preset:
        for k in ("incr_min_words", "incr_max_words", "incr_max_wait_s"):
            session_config.pop(k, None)
        session_config.update(preset)
        _w = os.environ.get("BP_INCR_MAX_WAIT_S")   # test override: the preset otherwise always wins over the env
        if _w and "incr_max_wait_s" in preset:
            session_config["incr_max_wait_s"] = float(_w)

# Pre-VAD Silence Detection Configuration
# Threshold calibrated based on user testing:
# - Finger clicks: ~0.015 (should block)
# - User speech: ~0.05-0.06 (should allow)
# - Background noise: ~0.002 (should block)
SILENCE_RMS_THRESHOLD = float(os.environ.get("BP_SILENCE_RMS", "0.005"))  # RMS pre-filter: blocks background noise from triggering VAD/STT false positives
PRE_VAD_BUFFER_DURATION = 0.5 # seconds, how much audio to buffer before checking RMS

# Speaker Voices Directory and Metadata
# Configurable via BP_VOICES_DIR; default is `voices` (renamed from speaker_voices).
VOICES_DIR = os.environ.get("BP_VOICES_DIR", "voices")
os.makedirs(VOICES_DIR, exist_ok=True)


def _safe_voice_name(name: str) -> str:
    """Local filename policy; rejects names that are empty or only dots."""
    cleaned = "".join(c for c in name if c.isalnum() or c in (" ", ".", "_")).strip()
    if not cleaned or not cleaned.strip("."):
        raise HTTPException(status_code=400, detail="Invalid voice name.")
    return cleaned


def _voice_path(filename: str) -> str:
    """Resolve `filename` inside VOICES_DIR or raise 400 (blocks ../, backslash traversal and absolute paths)."""
    if not filename or filename in (".", "..") or "/" in filename or "\\" in filename:  # not a separator on POSIX, but never produced by _safe_voice_name and is one on Windows
        raise HTTPException(status_code=400, detail="Invalid voice path.")
    base = os.path.realpath(VOICES_DIR)
    path = os.path.realpath(os.path.join(base, filename))
    try:
        inside = os.path.commonpath([base, path]) == base
    except ValueError:  # different drives on Windows
        inside = False
    if not inside:
        raise HTTPException(status_code=400, detail="Invalid voice path.")
    return path


def _safe_speaker_wav(path: Optional[str]) -> Optional[str]:
    """speaker_wav_path comes from the unauthenticated /initialize endpoint and the WebSocket.
    Only files inside VOICES_DIR are allowed; anything else is dropped (no cloning, no file read)."""
    if not path:
        return path
    base = os.path.realpath(VOICES_DIR)
    resolved = os.path.realpath(path)
    try:
        inside = os.path.commonpath([base, resolved]) == base
    except ValueError:  # different drives on Windows
        inside = False
    if not inside:
        logging.warning("Backend: Ignoring speaker_wav_path outside the speaker voices directory.")
        return None
    return path

# Dictionary to store active sessions and their models
# Key: client_info (str), Value: Dict[str, Any] containing session_config and model instances
active_sessions: Dict[str, Dict[str, Any]] = {}

# Dictionary to track ongoing model conversions
_ongoing_conversions: Dict[str, asyncio.Lock] = {}

# Dictionary for per-session locks (prevents race conditions)
_session_locks: Dict[str, asyncio.Lock] = {}

# ===== Model Pool with Bounds (P0) ======================================

# One instance per (stage, engine, config) per process, shared across sessions.
# Configurable limits per stage; LRU eviction when limits exceeded.
MODEL_POOL_CONFIG = {
    "stt": {"max_instances": 3, "idle_ttl_s": 300},      # 3 STT models max, 5 min idle TTL
    "mt": {"max_instances": 5, "idle_ttl_s": 300},       # 5 MT models max
    "tts": {"max_instances": 5, "idle_ttl_s": 300},      # 5 TTS models max
    "vad": {"max_instances": 2, "idle_ttl_s": 600},      # VAD is tiny, rarely pooled
}

# Model pool: key=(stage, engine, config_hash) -> {"instance": obj, "ref_count": int, "last_used": float, "created_at": float}
_model_pool: Dict[tuple, Dict[str, Any]] = {}
_model_pool_locks: Dict[tuple, asyncio.Lock] = {}

def _pool_key(stage: str, engine: str, **config) -> tuple:
    """Stable key for a model instance based on stage, engine, and config."""
    import hashlib
    import json
    cfg_str = json.dumps(config, sort_keys=True)
    cfg_hash = hashlib.md5(cfg_str.encode()).hexdigest()[:8]
    return (stage, engine, cfg_hash)

async def get_pooled_model(stage: str, engine: str, factory: Callable, **config) -> tuple:
    """
    Get or create a pooled model instance.
    Returns (model_instance, is_new) where is_new=True if freshly created.
    """
    key = _pool_key(stage, engine, **config)
    
    # Get or create lock for this key
    if key not in _model_pool_locks:
        _model_pool_locks[key] = asyncio.Lock()
    
    async with _model_pool_locks[key]:
        if key in _model_pool:
            # Existing instance - increment ref count
            _model_pool[key]["ref_count"] += 1
            _model_pool[key]["last_used"] = time.time()
            return _model_pool[key]["instance"], False
        
        # Check if we need to evict (per-stage limit)
        stage_limit = MODEL_POOL_CONFIG.get(stage, {}).get("max_instances", 10)
        current_stage_count = sum(1 for k in _model_pool if k[0] == stage)
        
        if current_stage_count >= stage_limit:
            # LRU eviction: find oldest unused model in this stage
            candidates = [(k, v) for k, v in _model_pool.items() if k[0] == stage and v["ref_count"] == 0]
            if candidates:
                oldest = min(candidates, key=lambda x: x[1]["last_used"])
                evict_key = oldest[0]
                logging.info(f"Backend: Evicting LRU model {evict_key} (stage={stage}, limit={stage_limit})")
                del _model_pool[evict_key]
            else:
                logging.warning(f"Backend: Model pool limit reached for {stage} ({stage_limit}), but all instances in use")
        
        # Create new instance
        logging.info(f"Backend: Creating new pooled {stage}/{engine} instance (key={key})")
        model = factory()
        _model_pool[key] = {
            "instance": model,
            "ref_count": 1,
            "last_used": time.time(),
            "created_at": time.time(),
            "stage": stage,
            "engine": engine,
            "config": config
        }
        return model, True


def release_pooled_model(stage: str, engine: str, **config) -> bool:
    """
    Decrement ref count; delete if zero and idle TTL expired.
    Returns True if model was actually released (ref_count hit 0 and TTL expired).
    """
    key = _pool_key(stage, engine, **config)
    if key not in _model_pool:
        return False
    
    _model_pool[key]["ref_count"] -= 1
    
    if _model_pool[key]["ref_count"] <= 0:
        # Check idle TTL against last_used (do not reset it here — that would
        # make the TTL check always ~0 and the delete dead code).
        idle_ttl = MODEL_POOL_CONFIG.get(stage, {}).get("idle_ttl_s", 300)
        if time.time() - _model_pool[key]["last_used"] >= idle_ttl:
            del _model_pool[key]
            if key in _model_pool_locks:
                del _model_pool_locks[key]
            logging.info(f"Backend: Released pooled {stage}/{engine} (key={key}) after idle TTL")
            return True
    return False


def cleanup_session_models(client_info: str):
    """Called when a session disconnects - releases its model references."""
    session_data = active_sessions.get(client_info)
    if not session_data:
        return
    
    config = session_data.get("session_config", {})
    
    # Release STT
    if session_data.get("stt_model"):
        stt_size = config.get("stt_model_size", "base")
        release_pooled_model("stt", _effective_stt_engine(config), **session_data.get("stt_pool_config", {"model_size": stt_size}))
    
    # Release MT models
    for mt_key, mt_model in session_data.get("mt_models", {}).items():
        if mt_model:
            src, tgt = mt_key.split("-", 1)
            release_pooled_model("mt", config.get("mt_engine", "opus-mt"), source=src, target=tgt, device=BP_MT_DEVICE)
    
    # Release TTS
    if session_data.get("tts_engine"):
        tts_choice = config.get("tts_model_choice", "piper")
        release_pooled_model("tts", tts_choice)
    
    # VAD is tiny, not pooled
    
    logging.info(f"Backend: Session {client_info} model refs released")


def get_model_pool_stats() -> Dict[str, Any]:
    """Return current pool stats for /metrics."""
    return {
        "total_instances": len(_model_pool),
        "by_stage": {
            stage: sum(1 for k in _model_pool if k[0] == stage)
            for stage in ("vad", "stt", "mt", "tts", "unified")
        },
        "details": [
            {
                "stage": k[0], "engine": k[1], "config_hash": k[2],
                "ref_count": v["ref_count"],
                "age_s": round(time.time() - v["created_at"], 1),
                "idle_s": round(time.time() - v["last_used"], 1),
            }
            for k, v in _model_pool.items()
        ]
    }


def _cleanup_idle_models():
    """Background task to clean up idle models. Called periodically."""
    now = time.time()
    for key, info in list(_model_pool.items()):
        stage = key[0]
        idle_ttl = MODEL_POOL_CONFIG.get(stage, {}).get("idle_ttl_s", 300)
        if info["ref_count"] == 0 and (now - info["last_used"]) >= idle_ttl:
            logging.info(f"Backend: Cleaning up idle model {key} (stage={stage})")
            del _model_pool[key]
            if key in _model_pool_locks:
                del _model_pool_locks[key]


# Available MT models for hybrid system
AVAILABLE_MT_MODELS = {
    "opus_mt": "CTranslate2 optimized Opus-MT models",
    "nllb": "NLLB-200 model for low-resource language pairs"
}

def get_session_lock(client_info: str) -> asyncio.Lock:
    """
    Get or create a lock for a specific session to prevent race conditions.
    
    This lock ensures thread-safe access to session_config during
    concurrent config updates from the same client.
    """
    if client_info not in _session_locks:
        _session_locks[client_info] = asyncio.Lock()
    return _session_locks[client_info]

def authorize_speaker_wav(path: Optional[str]) -> Optional[str]:
    """Only existing local reference files may be selected, by filename or legacy path."""
    if not path:
        return None
    if os.path.dirname(path):
        safe = _safe_speaker_wav(path)
        if not safe:
            raise HTTPException(status_code=403, detail="Voice reference is not available")
        name = os.path.basename(safe)
    else:
        name = path
    resolved = _voice_path(name)
    if name not in _reference_names():
        raise HTTPException(status_code=403, detail="Voice reference is not available")
    return resolved


def get_mt_model_name(source_lang: str, target_lang: str) -> str:
    """Constructs the MT model name based on source and target languages."""
    return f"Helsinki-NLP/opus-mt-{source_lang}-{target_lang}"

async def _convert_mt_model(model_name: str, websocket: Optional[WebSocket] = None):
    """Converts an Opus-MT model to CTranslate2 format using a subprocess."""
    model_key = model_name.replace('Helsinki-NLP/', '').replace('/', '-')
    ct2_model_dir = os.path.join("ct2_models", model_key)

    if os.path.exists(ct2_model_dir):
        logging.info(f"Backend: CTranslate2 model already exists for {model_name} at {ct2_model_dir}. Skipping conversion.")
        return

    logging.info(f"Backend: Starting conversion of {model_name} to CTranslate2 format...")
    command = [
        sys.executable,
        "backend/mt/convert_opus_mt_to_ct2.py",
        "--model_name", model_name
    ]
    
    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE
    )
    stdout, stderr = await process.communicate()

    if process.returncode != 0:
        error_message = f"Failed to convert MT model {model_name}. STDOUT: {stdout.decode().strip()}, STDERR: {stderr.decode().strip()}"
        logging.error(f"Backend: ERROR: {error_message}")
        raise RuntimeError(error_message)
    
    logging.info(f"Backend: Successfully converted {model_name} to CTranslate2 format.")

# --- Model Initialization Functions ---
def local_stt_source(model: str) -> str:
    """Resolve STT model: local CT2 dir first, then HF name (for BP_SK_STT_MODEL quality tier)."""
    from faster_whisper.utils import download_model
    candidates = (model, os.path.join("ct2_models", f"whisper-{model}"))
    for directory in candidates:
        if os.path.isfile(os.path.join(directory, "model.bin")):
            return os.path.abspath(directory)
    # Not a local CT2 dir — treat as a HuggingFace model name (e.g. kinit/whisper-large-v3-turbo-sk)
    try:
        return download_model(model, local_files_only=False)
    except Exception:
        raise HTTPException(status_code=409, detail=f"STT assets missing for {model}. Run approved setup first; no runtime download was started.")


async def _initialize_stt_model(session_data: Dict[str, Any], stt_model_size: str = DEFAULT_STT_MODEL_SIZE):
    """Initializes the STT model for a given session via the engine registry or HTTP provider gateway."""
    from backend.providers import get_provider, ProviderSTTAdapter, load_gateway_config
    config = session_data.get("session_config", {})
    stt_engine = _effective_stt_engine(config)
    prov = get_provider(stt_engine)
    is_remote_provider = bool(prov and prov.get("kind") != "local" and "stt" in (prov.get("stages") or []))
    if is_remote_provider and not prov.get("configured"):
        gw = load_gateway_config()
        if (gw.get("provider") or {}).get("fallback_to_local", True):
            logging.warning(f"Backend: STT provider '{stt_engine}' not configured; falling back to faster_whisper.")
            stt_engine = "faster_whisper"
            config["stt_engine"] = stt_engine
            is_remote_provider = False
    if is_remote_provider:
        gw_models = load_gateway_config().get("models") or {}
        model_id = config.get("stt_model") or gw_models.get("stt") or prov.get("default_model")
        pool_config = {"provider": stt_engine, "model": model_id, "base_url": prov.get("base_url") or ""}
        if session_data.get("stt_model") is None or session_data.get("stt_pool_config") != pool_config:
            def prov_factory():
                return ProviderSTTAdapter(provider_id=stt_engine, model_id=model_id)
            if session_data.get("stt_pool_config"):
                release_pooled_model("stt", stt_engine, **session_data["stt_pool_config"])
            session_data["stt_model"], _ = await get_pooled_model("stt", stt_engine, prov_factory, **pool_config)
            session_data["stt_pool_config"] = pool_config
        return

    if stt_engine == "faster_whisper":
        stt_model_size = local_stt_source(stt_model_size)
        config["stt_model_size"] = stt_model_size
    beam = int(config.get("beam_size", os.environ.get("BP_STT_BEAM_SIZE", "5")))
    pool_config = {"model_size": stt_model_size, "device": config.get("stt_device", BP_DEVICE),
                   "compute_type": config.get("stt_compute_type", BP_COMPUTE_TYPE), "beam_size": beam}
    current_stt_model = session_data.get("stt_model")
    if current_stt_model is None or session_data.get("stt_pool_config") != pool_config:
        init_start = time.perf_counter()
        logging.info(f"Backend: Session {session_data['client_info']}: Getting pooled {stt_engine} STT model '{stt_model_size}' at {time.strftime('%H:%M:%S', time.localtime(init_start))}...")
        def stt_factory():
            return instantiate("stt", stt_engine, **pool_config)
        if session_data.get("stt_pool_config"):
            release_pooled_model("stt", stt_engine, **session_data["stt_pool_config"])
        session_data["stt_model"], is_new = await get_pooled_model(
            "stt", stt_engine, stt_factory, **pool_config)
        session_data["stt_pool_config"] = pool_config
        init_end = time.perf_counter()
        logging.info(f"Backend: Session {session_data['client_info']}: STT {'created' if is_new else 'reused'} at {time.strftime('%H:%M:%S', time.localtime(init_end))}. Duration: {init_end - init_start:.2f}s")
    else:
        logging.info(f"Backend: Session {session_data['client_info']}: {stt_engine} STT model '{stt_model_size}' already initialized.")

async def _initialize_captioner(session_data: Dict[str, Any], source_lang: str):
    """T044: lazily create this session's SessionCaptioner (streaming partial-text captions,
    additive only — see backend/stt/streaming_captions.py). Best-effort: any failure here
    (missing dep, model load error) disables captions for this session but must never block or
    break the real STT/MT/TTS pipeline, which doesn't depend on this at all."""
    if session_data.get("captioner") is not None:
        return
    if not STREAMING_CAPTIONS_AVAILABLE or os.environ.get("BP_ENABLE_STREAMING_CAPTIONS") != "1":
        return
    try:
        base_model_dir = local_stt_source("base")
        init_start = time.perf_counter()
        session_data["captioner"] = SessionCaptioner(source_lang=source_lang, model_dir=base_model_dir)
        logging.info(f"Backend: Session {session_data['client_info']}: SessionCaptioner initialized in {time.perf_counter() - init_start:.2f}s.")
    except Exception as e:
        logging.error(f"Backend: Session {session_data['client_info']}: SessionCaptioner init failed, captions disabled for this session: {e}")
        session_data["captioner"] = None

async def _initialize_mt_model(session_data: Dict[str, Any], source_lang: str, target_lang: str, websocket: Optional[WebSocket] = None):
    """Initializes MT for a session — either an API provider (NVIDIA NIM, OpenRouter, Gemini, OpenAI/Ollama, custom) or local CTranslate2MT."""
    from backend.providers import get_provider, ProviderMTAdapter, load_gateway_config
    mt_models_for_session = session_data.setdefault("mt_models", {})
    model_key = f"{source_lang}-{target_lang}"

    if source_lang == target_lang:
        logging.info(f"Backend: Session {session_data['client_info']}: Skipping MT model initialization for {model_key} as source and target languages are the same.")
        if model_key in mt_models_for_session:
            del mt_models_for_session[model_key]
        return

    config = session_data.get("session_config", {})
    gw = load_gateway_config()
    gw_prov = gw.get("provider") or {}
    gw_eng = gw.get("engines") or {}
    mt_engine = config.get("mt_engine") or (
        gw_prov.get("mt_provider") if gw_prov.get("mt_provider") not in (None, "", "local_modular") else gw_eng.get("mt_engine", "opus-mt")
    )
    prov = get_provider(mt_engine)
    if prov and prov.get("kind") != "local" and "mt" in (prov.get("stages") or []):
        if prov.get("configured"):
            gw_models = load_gateway_config().get("models") or {}
            custom_ep = gw_prov.get("custom_endpoint") or None
            base_url = custom_ep if mt_engine == gw_prov.get("active_provider") and custom_ep else None
            mt_models_for_session[model_key], _ = await get_pooled_model(
                "mt", mt_engine,
                lambda: ProviderMTAdapter(provider_id=mt_engine, base_url=base_url),
                source=source_lang, target=target_lang, provider=mt_engine, base_url=base_url or prov.get("base_url") or "",
                model=gw_models.get("mt") or "",
            )
            return
        if gw_prov.get("fallback_to_local", True):
            logging.warning(f"Backend: MT provider '{mt_engine}' not configured; falling back to local opus-mt.")
            mt_engine = "opus-mt"
        else:
            raise HTTPException(status_code=409, detail=f"MT provider '{mt_engine}' is not configured ({prov.get('ready_reason')}).")

    mt_model_name = get_mt_model_name(source_lang, target_lang)
    mt_model_path = f"ct2_models/{mt_model_name.replace('/', '--')}"

    if model_key not in mt_models_for_session or getattr(mt_models_for_session[model_key], "ctranslate2_model_dir", None) != mt_model_path:
        # Acquire a lock for this model key to prevent multiple simultaneous conversions
        if model_key not in _ongoing_conversions:
            _ongoing_conversions[model_key] = asyncio.Lock()
        
        async with _ongoing_conversions[model_key]:
            # Re-check if model is already initialized or converted after acquiring lock
            if model_key in mt_models_for_session and getattr(mt_models_for_session[model_key], "ctranslate2_model_dir", None) == mt_model_path:
                logging.info(f"Backend: Session {session_data['client_info']}: CTranslate2MT for {model_key} already initialized by another task.")
                return
            if not all(os.path.isfile(os.path.join(mt_model_path, name)) for name in ("model.bin", "tokenizer_config.json")):
                raise HTTPException(status_code=409, detail=f"MT assets missing for {model_key}. Run the approved setup/conversion before initializing; no runtime download was started.")

            init_start = time.time()
            logging.info(f"Backend: Session {session_data['client_info']}: Getting pooled MT for {model_key} at {time.strftime('%H:%M:%S', time.localtime(init_start))}...")
            try:
                # Licence gate: allow_noncommercial from session config (default False)
                mt_engine_local = "opus-mt" if mt_engine in ("opus_mt", "opus-mt") else mt_engine
                allow_nc = config.get("allow_noncommercial", False)
                allow_unk = config.get("allow_unknown_license", False)
                
                def mt_factory():
                    return instantiate("mt", mt_engine_local, model_path=mt_model_path, device=BP_MT_DEVICE,
                                      allow_noncommercial=allow_nc, allow_unknown=allow_unk)
                
                mt_models_for_session[model_key], is_new = await get_pooled_model(
                    "mt", mt_engine_local, mt_factory, source=source_lang, target=target_lang, device=BP_MT_DEVICE
                )
                init_end = time.time()
                logging.info(f"Backend: Session {session_data['client_info']}: MT {'created' if is_new else 'reused'} on CPU at {time.strftime('%H:%M:%S', time.localtime(init_end))}. Duration: {init_end - init_start:.2f}s")
            except PermissionError as pe:
                # Licence gate blocked it — log and raise with context
                logging.error(f"Backend: Session {session_data['client_info']}: MT licence gate blocked '{model_key}': {pe}")
                raise HTTPException(status_code=403, detail=str(pe))
            except Exception as e:
                logging.error(f"Backend: Session {session_data['client_info']}: ERROR: Failed to initialize CTranslate2MT for {model_key}: {e}")
                if model_key in mt_models_for_session:
                    del mt_models_for_session[model_key]
                raise HTTPException(status_code=500, detail=f"Failed to initialize CTranslate2MT for {model_key} after conversion: {e}")
    else:
        logging.info(f"Backend: Session {session_data['client_info']}: CTranslate2MT for {model_key} already initialized.")

async def _initialize_tts_models(session_data: Dict[str, Any], tts_model_choice: str, speaker_wav_path: Optional[str], speaker_text: Optional[str], speaker_lang: Optional[str]):
    """Initializes the selected TTS engine or HTTP provider for a session."""
    from backend.providers import get_provider, resolve_tts_for_provider, load_gateway_config
    target = (session_data.get("session_config") or {}).get("target_lang", "")
    raw_choice = tts_model_choice
    prov = get_provider(raw_choice)
    if prov and prov.get("kind") != "local" and "tts" in (prov.get("stages") or []):
        if prov.get("configured"):
            gw = load_gateway_config()
            gw_models = gw.get("models") or {}
            custom_ep = (gw.get("provider") or {}).get("custom_endpoint") or None
            base_url = custom_ep if raw_choice == (gw.get("provider") or {}).get("active_provider") and custom_ep else None
            canonical = target_tts_engine(raw_choice, target)
            session_data["session_config"]["tts_model_choice"] = canonical
            session_data["tts_engine"], _ = await get_pooled_model(
                "tts", canonical,
                lambda: resolve_tts_for_provider(raw_choice, base_url=base_url),
                provider=raw_choice, base_url=base_url or prov.get("base_url") or "",
                model=gw_models.get("tts") or "", voice=gw.get("voice") or "",
            )
            session_data["tts_engine_name"] = canonical
            return
        elif (load_gateway_config().get("provider") or {}).get("fallback_to_local", True):
            logging.warning(f"Backend: TTS provider '{raw_choice}' not configured; falling back to piper.")
            tts_model_choice = "piper"

    tts_model_choice = target_tts_engine(tts_model_choice, target)
    session_data["session_config"]["tts_model_choice"] = tts_model_choice
    # Licence gate flags from session config
    allow_nc = session_data.get("session_config", {}).get("allow_noncommercial", False)
    allow_unk = session_data.get("session_config", {}).get("allow_unknown_license", False)

    try:
        # Use the central registry — it validates availability + licence
        factory = lambda: instantiate("tts", tts_model_choice,
                                       allow_noncommercial=allow_nc, allow_unknown=allow_unk)
    except PermissionError as pe:
        logging.warning(f"Backend: Session {session_data['client_info']}: TTS licence gate blocked '{tts_model_choice}': {pe}")
        session_data["tts_engine"] = None
        session_data["tts_engine_name"] = None
        return
    except KeyError:
        logging.warning(f"Backend: Session {session_data['client_info']}: Skipping TTS initialization as '{tts_model_choice}' is unknown.")
        session_data["tts_engine"] = None
        session_data["tts_engine_name"] = None
        return
    except RuntimeError as re:
        # Engine not installed here (e.g., XTTS without torch, OmniVoice without GPU deps)
        logging.warning(f"Backend: Session {session_data['client_info']}: TTS engine '{tts_model_choice}' not available here: {re}")
        session_data["tts_engine"] = None
        session_data["tts_engine_name"] = None
        return

    if session_data.get("tts_engine") is not None and session_data.get("tts_engine_name") == tts_model_choice:
        logging.info(f"Backend: Session {session_data['client_info']}: TTS engine '{tts_model_choice}' already initialized.")
        return

    init_start = time.time()
    logging.info(f"Backend: Session {session_data['client_info']}: Getting pooled TTS engine '{tts_model_choice}' at {time.strftime('%H:%M:%S', time.localtime(init_start))}...")
    try:
        session_data["tts_engine"], is_new = await get_pooled_model(
            "tts", tts_model_choice, factory
        )
        session_data["tts_engine_name"] = tts_model_choice
        session_data["session_config"]["tts_model_choice"] = tts_model_choice
        init_end = time.time()
        logging.info(f"Backend: Session {session_data['client_info']}: TTS {'created' if is_new else 'reused'} at {time.strftime('%H:%M:%S', time.localtime(init_end))}. Duration: {init_end - init_start:.2f}s.")
    except Exception as e:
        logging.error(f"Backend: Session {session_data['client_info']}: ERROR: Failed to initialize TTS engine '{tts_model_choice}': {e}")
        session_data["tts_engine"] = None
        session_data["tts_engine_name"] = None
        raise

async def _initialize_vad_instance(session_data: Dict[str, Any]):
    """Initializes the WebRTC VAD instance for a given session via the engine registry."""
    current_vad_instance = session_data.get("vad_instance")
    if current_vad_instance is None:
        init_start = time.time()
        logging.info(f"Backend: Session {session_data['client_info']}: Getting pooled WebRTC VAD with aggressiveness={VAD_AGGRESSIVENESS} at {time.strftime('%H:%M:%S', time.localtime(init_start))}...")
        
        def vad_factory():
            vad_obj = instantiate("vad", "webrtcvad")
            if hasattr(vad_obj, "set_aggressiveness"):
                vad_obj.set_aggressiveness(VAD_AGGRESSIVENESS)
            return vad_obj
        
        session_data["vad_instance"], is_new = await get_pooled_model("vad", "webrtcvad", vad_factory)
        # Override aggressiveness if the pooled instance was reused
        if hasattr(session_data["vad_instance"], "set_aggressiveness"):
            session_data["vad_instance"].set_aggressiveness(VAD_AGGRESSIVENESS)
        init_end = time.time()
        logging.info(f"Backend: Session {session_data['client_info']}: VAD {'created' if is_new else 'reused'} at {time.strftime('%H:%M:%S', time.localtime(init_end))}. Duration: {init_end - init_start:.2f}s")
    else:
        logging.info(f"Backend: Session {session_data['client_info']}: WebRTC VAD already initialized.")


async def initialize_all_models(client_info: str, source_lang: str, target_lang: str, tts_model_choice: str, stt_model_size: str = DEFAULT_STT_MODEL_SIZE, speaker_wav_path: Optional[str] = None, speaker_text: Optional[str] = None, speaker_lang: Optional[str] = None, vad_enabled_param: bool = True, websocket: Optional[WebSocket] = None):
    """Initializes all necessary models (STT, MT, TTS, VAD) for a given session."""
    speaker_wav_path = _safe_speaker_wav(speaker_wav_path)  # shared choke point: HTTP /initialize and WebSocket

    # --- Resolve language pack for per-language VAD/timing config ---
    pack = None
    try:
        from scripts.language_packs import load as _load_pack
        pack = _load_pack(f"{source_lang}-{target_lang}")   # the pack file itself: carries the `vad` block
    except Exception:
        pack = None  # no pack for this pair: global defaults below

    from backend.providers import load_gateway_config
    gw_cfg = load_gateway_config()
    gw_vad = gw_cfg.get("vad") or {}
    gw_pipe = gw_cfg.get("pipeline") or {}
    gw_eng = gw_cfg.get("engines") or {}
    gw_prov = gw_cfg.get("provider") or {}

    from backend.latency_profiles import resolve_profile
    pack, profile_name = resolve_profile(pack or {}, os.environ.get("BP_PROFILE", "default"))
    profile_stt = pack.get("stt", {}) if profile_name != "default" else {}
    stt_model_size = profile_stt.get("model", stt_model_size)
    pack_vad = pack.get("vad", {})
    # Precedence: env override > language pack > gateway config > module default.
    vad_silence_s = float(os.environ.get("BP_VAD_SILENCE_S") or pack_vad.get("silence_timeout_s") or (gw_vad.get("silence_timeout_ms", SILENCE_TIMEOUT * 1000) / 1000.0))
    vad_max_segment_s = float(os.environ.get("BP_VAD_MAX_SEGMENT_S") or pack_vad.get("max_segment_s") or (gw_vad.get("max_segment_ms", MAX_SEGMENT_S * 1000) / 1000.0))
    barge_in = os.environ.get("BP_BARGE_IN") == "1"
    # Incremental (simultaneous) mode: translate agreed words while the speaker is still talking.
    incremental = (os.environ.get("BP_INCREMENTAL") or str(pack_vad.get("incremental", gw_pipe.get("incremental", "")))).lower() in ("1", "true")

    session_data = active_sessions.setdefault(client_info, {
        "client_info": client_info,
        "stt_model": None,
        "mt_models": {},
        "tts_engine": None,
        "tts_engine_name": None,
        "vad_instance": None,
        "active_pipeline_task": None,  # T043: see handle_audio_stream's session dict for why. This is the OTHER session-init path (app.py's /ws route calls initialize_all_models before handle_audio_stream, so its setdefault runs first) — same keys required here or they're silently missing.
        "model_call_lock": asyncio.Lock(),  # T046
        "captioner": None,  # T044
        "captioner_lock": asyncio.Lock(),  # T044
        "last_transcription_text": None,  # Last non-empty streaming transcription, promoted to final if the tail segment is too short
        "session_config": { # Store a copy of the config for easy access
            "source_lang": source_lang,
            "target_lang": target_lang,
            "tts_model_choice": tts_model_choice,
            "stt_model_size": stt_model_size,
            "speaker_wav_path": speaker_wav_path,
            "speaker_text": speaker_text,
            "speaker_lang": speaker_lang,
            "vad_enabled": vad_enabled_param,
            # Per-language VAD/timing config (German-style end-of-sentence gating for all languages)
            "vad_silence_timeout_s": vad_silence_s,
            "vad_max_segment_s": vad_max_segment_s,
            "barge_in": barge_in,
            "incremental": incremental,
            "vad_end_of_sentence_gating": pack_vad.get("end_of_sentence_gating", True),
            "language_pack": pack or {},
        }
    })

    session_data["session_config"].update({
        "source_lang": source_lang,
        "target_lang": target_lang,
        "tts_model_choice": tts_model_choice,
        "stt_model_size": stt_model_size,
        "speaker_wav_path": speaker_wav_path,
        "speaker_text": speaker_text,
        "speaker_lang": speaker_lang,
        "vad_enabled": vad_enabled_param,
        "vad_silence_timeout_s": vad_silence_s,
        "vad_max_segment_s": vad_max_segment_s,
        "vad_end_of_sentence_gating": pack_vad.get("end_of_sentence_gating", True),
        "barge_in": barge_in,
        "incremental": incremental,
        "language_pack": pack or {},
    })
    _apply_strategy(session_data["session_config"])

    # Set and clear profile-only options even when a session already exists.
    config = session_data["session_config"]
    if config.get("latency_profile", "default") != "default":
        for key in ("stt_device", "stt_compute_type", "beam_size"):
            config.pop(key, None)
    config["latency_profile"] = profile_name
    for source, dest in (("device", "stt_device"), ("compute_type", "stt_compute_type"), ("beam_size", "beam_size")):
        if source in profile_stt:
            config[dest] = profile_stt[source]
    if "engine" in profile_stt and gw_prov.get("stt_provider", "local_modular") == "local_modular":
        config["stt_engine"] = profile_stt["engine"]
    elif not config.get("stt_engine"):
        config["stt_engine"] = gw_prov.get("stt_provider") if gw_prov.get("stt_provider") not in (None, "", "local_modular") else gw_eng.get("stt_engine", DEFAULT_STT_ENGINE)
    if not config.get("mt_engine"):
        config["mt_engine"] = gw_prov.get("mt_provider") if gw_prov.get("mt_provider") not in (None, "", "local_modular") else gw_eng.get("mt_engine", "opus-mt")

    logging.info(f"Backend: Session {client_info}: Initializing models at {time.strftime('%H:%M:%S', time.localtime(time.time()))}...")

    upgraded = _pick_stt_model(source_lang, stt_model_size)
    if upgraded != stt_model_size:
        stt_model_size = upgraded
        session_data["session_config"]["stt_model_size"] = stt_model_size

    # A model override is not an evaluation receipt. Every route stays experimental
    # until its full current STT/MT/TTS path has matching reviewed evidence.
    session_data["session_config"]["stt_experimental_sk"] = source_lang.startswith("sk")
    session_data["route_status"] = {"pair": f"{source_lang}-{target_lang}",
        "status": "experimental", "reason": "Models may be ready; full live route quality and cloned-voice acceptance remain unverified."}
    await _initialize_stt_model(session_data, stt_model_size)
    await _initialize_mt_model(session_data, source_lang, target_lang, websocket)
    if source_lang != "en" and source_lang != target_lang: # Also initialize en-target for auto-detection fallback, but only if not already the target
        await _initialize_mt_model(session_data, "en", target_lang, websocket)
    await _initialize_tts_models(session_data, tts_model_choice, speaker_wav_path, speaker_text, speaker_lang)
    await _initialize_vad_instance(session_data)
    await _initialize_captioner(session_data, source_lang)  # T044, best-effort, never blocks the above

    logging.info(f"Backend: Session {client_info}: All models initialized (or attempted to initialize) at {time.strftime('%H:%M:%S', time.localtime(time.time()))}.")
    return {"status": "success", "message": "Models initialized.", "route_status": session_data["route_status"]}

@router.get("/routes", summary="Declared routes and installed assets; no model loading")
async def route_inventory():
    from scripts.language_packs import all_packs, resolve
    routes = []
    for pack in all_packs():
        assets = resolve(pack)
        stt_cfg = pack.get("stt", {})
        # local_stt_source only applies to faster_whisper; Parakeet models are downloaded
        # from HuggingFace at runtime by transformers and don't live under ct2_models/
        if stt_cfg.get("engine") == "faster_whisper":
            try:
                assets["stt"] = local_stt_source(stt_cfg.get("model", ""))
            except HTTPException as exc:
                assets["stt"] = None
                assets["errors"].append(exc.detail)
        else:
            assets["stt"] = stt_cfg.get("model")
        assets["resolved"] = not assets["errors"]
        routes.append({"pair": pack["pair"], "source": pack["source"], "target": pack["target"],
            "assets": assets, "route_status": {"pair": pack["pair"], "status": "experimental",
            "reason": "Full live route acceptance is pending."}})
    return {"routes": routes}


# --- Adaptive Gateway Config, Providers & Capabilities API ---
from backend.providers import (
    GATEWAY_PRESETS,
    apply_gateway_patch,
    gateway_snapshot,
    get_provider,
    list_providers,
    load_gateway_config,
    register_custom_provider,
    remove_custom_provider,
    reset_gateway_config,
    test_provider_connection,
)


@router.get("/capabilities", summary="System capabilities, routes (UI caps contract), presets, and providers")
async def api_capabilities():
    from scripts.language_packs import all_packs, resolve
    gw = load_gateway_config()
    routes = []
    for pack in all_packs():
        assets = resolve(pack)
        stt_cfg = pack.get("stt", {})
        if stt_cfg.get("engine") == "faster_whisper":
            try:
                assets["stt"] = local_stt_source(stt_cfg.get("model", ""))
            except HTTPException as exc:
                assets["stt"] = None
                assets["errors"].append(exc.detail)
        else:
            assets["stt"] = stt_cfg.get("model")
        assets["resolved"] = not assets["errors"]
        tier = "speech" if (assets["resolved"] and assets.get("tts")) else ("captions" if (assets.get("stt") and assets.get("mt")) else "setup")
        routes.append({
            "pair": pack["pair"],
            "source": pack["source"],
            "target": pack["target"],
            "tier": tier,
            "voice": assets.get("tts") or None,
            "reason": (assets.get("errors") or [""])[0],
            "assets": assets,
            "route_status": {"pair": pack["pair"], "status": "experimental", "reason": "Live route verified per local assets/provider."},
        })
    _, profile = _router_hardware(None)
    return {
        "routes": routes,
        "config_endpoint": "/api/config",
        "schema_endpoint": "/api/config/schema",
        "providers_endpoint": "/api/providers",
        "models_endpoint": "/api/models",
        "hardware_profile": profile,
        "presets": [
            {"id": pid, "label": p["label"], "description": p["description"]}
            for pid, p in GATEWAY_PRESETS.items()
        ],
        "providers": list_providers(),
        "active_provider": (gw.get("provider") or {}).get("active_provider", "local_modular"),
        "active_mode": gw.get("mode", "live"),
        "active_goal": gw.get("goal", "near_realtime"),
        "active_engines": gw.get("engines", {}),
        "active_rooms": gw.get("rooms", {}),
    }


@router.get("/config", summary="Get live gateway runtime config")
async def api_config_get():
    return gateway_snapshot()


@router.patch("/config", summary="Update live gateway runtime config")
@router.put("/config", summary="Update live gateway runtime config")
async def api_config_patch(body: dict, session=Depends(get_current_session)):
    try:
        apply_gateway_patch(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    snap = gateway_snapshot()
    return {"status": "success", **snap}


@router.post("/config/reset", summary="Reset gateway config to environment defaults")
async def api_config_reset(session=Depends(get_current_session)):
    reset_gateway_config()
    snap = gateway_snapshot()
    return {"status": "success", **snap}


@router.post("/config/preset/{preset_id}", summary="Apply a named gateway preset")
async def api_config_preset(preset_id: str, session=Depends(get_current_session)):
    try:
        apply_gateway_patch({"preset": preset_id})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    snap = gateway_snapshot()
    return {"status": "success", **snap}


@router.get("/config/schema", summary="Gateway config JSON schema")
async def api_config_schema():
    return {
        "schema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["live", "presentation", "room"]},
                "goal": {"type": "string", "enum": ["near_realtime", "voice_clone", "accuracy", "api_first"]},
                "voice_clone": {"type": "boolean"},
                "vad": {"type": "object", "properties": {"enabled": {"type": "boolean"}, "silence_timeout_ms": {"type": "integer"}, "speech_rms_threshold": {"type": "number"}}},
                "engines": {"type": "object", "properties": {"stt_engine": {"type": "string"}, "mt_engine": {"type": "string"}, "tts_engine": {"type": "string"}}},
                "provider": {"type": "object", "properties": {"active_provider": {"type": "string"}, "stt_provider": {"type": "string"}, "mt_provider": {"type": "string"}, "tts_provider": {"type": "string"}, "fallback_to_local": {"type": "boolean"}}},
            },
        },
        "presets": list(GATEWAY_PRESETS.keys()),
    }


@router.get("/providers", summary="List built-in + custom gateway providers and active selection")
async def api_providers_get():
    cfg = load_gateway_config()
    return {
        "providers": list_providers(),
        "active": cfg.get("provider", {}),
    }


@router.post("/providers", summary="Register custom API or local sidecar provider adapter")
async def api_providers_post(body: dict, session=Depends(get_current_session)):
    try:
        adapter = register_custom_provider(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"provider": adapter, "providers": list_providers()}


@router.post("/providers/{provider_id}/test", summary="Check provider readiness and connectivity")
async def api_providers_test(provider_id: str, session=Depends(get_current_session)):
    try:
        return await asyncio.to_thread(test_provider_connection, provider_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown provider '{provider_id}'")


@router.delete("/providers/{provider_id}", summary="Delete custom provider adapter")
async def api_providers_delete(provider_id: str, session=Depends(get_current_session)):
    try:
        removed = remove_custom_provider(provider_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not removed:
        raise HTTPException(status_code=404, detail=f"Custom provider '{provider_id}' not found")
    return {"removed": provider_id, "providers": list_providers()}


@router.post("/models", summary="Register a model or provider entry in config/models.user.json and optionally install")
async def api_models_post(body: dict, session=Depends(get_current_session)):
    from backend.catalog import save_user_entry
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Invalid payload")
    ref = (body.get("ref") or body.get("repo") or "").strip()
    if not ref:
        raise HTTPException(status_code=400, detail="ref is required")
    stage = (body.get("stage") or "tts").strip()
    if stage not in ("stt", "mt", "tts", "unified", "vad"):
        raise HTTPException(status_code=400, detail="Invalid stage")
    source_kind = (body.get("source_kind") or "hf").strip()
    engine = (body.get("engine") or "custom").strip()
    langs = body.get("languages") or ["en"]
    if isinstance(langs, str):
        langs = [s.strip() for s in langs.split(",") if s.strip()]
    model_id = ref.replace("/", "--")
    source_obj: Dict[str, Any] = {"kind": source_kind, "repo": ref, "files": {}}
    if source_kind == "local":
        source_obj["local_path"] = ref
    elif source_kind == "provider":
        prov = get_provider(engine) or get_provider(ref)
        if prov is None:
            raise HTTPException(status_code=404, detail=f"Unknown provider '{engine or ref}'")
        source_obj["provider_id"] = prov["id"]
    model_entry = {
        "id": model_id,
        "stage": stage,
        "name": body.get("name") or ref,
        "engine": engine,
        "languages": langs,
        "devices": ["cpu", "cuda", "mps"] if source_kind == "provider" else ["cpu", "cuda"],
        "min_ram_gb": 0 if source_kind == "provider" else 2,
        "clone": bool(body.get("clone", False)),
        "installed": False,
        "source": source_obj,
        "notes": "User catalog entry",
    }
    save_user_entry(model_entry)
    job_id = None
    if body.get("install") and source_kind in ("hf", "piper"):
        import uuid as _uuid
        job_id = _uuid.uuid4().hex
        with _install_lock:
            _install_jobs[job_id] = {"state": "queued", "progress": 0.0, "current": None, "log_tail": [], "error": None, "ids": [model_id]}
        t = threading.Thread(target=_install_worker, args=(job_id, [model_id]), daemon=True)
        t.start()
    return {"model": model_entry, "job_id": job_id}


def default_strategy(source_lang: Optional[str] = None, target_lang: Optional[str] = None) -> str:
    """Default cutting strategy from env or persistent gateway config.

    German is verb-final, so translation must wait for the whole phrase.
    BP_DEFAULT_STRATEGY still wins over everything.
    """
    env = os.environ.get("BP_DEFAULT_STRATEGY")
    if env and env in STRATEGIES:
        return env
    if (source_lang or "").lower().startswith("de") or (target_lang or "").lower().startswith("de"):
        return "phrase"
    try:
        val = (load_gateway_config().get("pipeline") or {}).get("default_strategy", "agree_short")
        if val in STRATEGIES:
            return val
    except Exception:
        pass
    return "agree"


@router.get("/session/config")
async def session_config():
    cfg = load_gateway_config()
    return {
        "default_strategy": default_strategy(),
        "mode": cfg.get("mode", "live"),
        "goal": cfg.get("goal", "near_realtime"),
        "provider": (cfg.get("provider") or {}).get("active_provider", "local_modular"),
    }


def _log_text(text) -> str:
    """Log lengths unless optional session logging is enabled."""
    return repr(text) if os.environ.get("BP_LOG_SESSIONS") == "1" else f"<{len(text or '')} chars>"


@router.post("/guest", summary="Start a short-lived anonymous local session")
@rate_limit("20/minute")
async def guest_session(request: Request):
    from backend.utils.auth import create_access_token
    guest_id = uuid.uuid4().hex
    return {"token": create_access_token(guest_id), "guest_id": guest_id}


REFERENCE_EXTENSIONS = {".wav", ".m4a", ".mp3", ".webm"}
MAX_VOICE_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_REFERENCE_SECONDS = 60
_reference_lock = threading.Lock()


def _reference_names():
    from pathlib import Path
    return sorted(p.name for p in Path(VOICES_DIR).iterdir()
                  if p.suffix.lower() in REFERENCE_EXTENSIONS and p.is_file() and not p.is_symlink())


def _validate_reference(contents: bytes, suffix: str):
    """Decode bounded audio, rejecting disguised files and audio longer than 60 seconds."""
    import subprocess
    import tempfile
    import math
    # ffmpeg decodes at most 61 seconds to bounded mono PCM; duration headers alone
    # can lie (and WebM recordings often omit them). No URLs or playlists accepted.
    formats = {".wav": "wav", ".m4a": "mov", ".mp3": "mp3", ".webm": "matroska"}
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "input" + suffix)
        with open(source, "wb") as out:
            out.write(contents)
        try:
            result = subprocess.run([
                "ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe",
                "-f", formats[suffix], "-i", source, "-map", "0:a:0", "-t", "61",
                "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1",
            ], capture_output=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            raise HTTPException(status_code=422, detail="Audio decoder unavailable or timed out")
    duration = len(result.stdout) / 32000
    if result.returncode or not math.isfinite(duration) or duration <= 0:
        raise HTTPException(status_code=422, detail="Invalid audio file")
    if duration > MAX_REFERENCE_SECONDS:
        raise HTTPException(status_code=413, detail="Voice reference exceeds 60 seconds")


@router.post("/voice-reference", summary="Save a local voice reference", response_model=Dict[str, str])
@rate_limit("10/minute")
async def upload_voice_reference(request: Request, file: UploadFile = File(...),
                                 session: GuestSession = Depends(get_current_session)):
    from pathlib import Path
    original = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    suffix = Path(original).suffix.lower()
    if suffix not in REFERENCE_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Use WAV, M4A, MP3 or WebM")
    stem = _safe_voice_name(Path(original).stem)[:100]
    chunks, size = [], 0
    try:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_VOICE_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Voice reference exceeds 15 MB")
            chunks.append(chunk)
    finally:
        await file.close()
    contents = b"".join(chunks)
    await asyncio.to_thread(_validate_reference, contents, suffix)
    with _reference_lock:
        if len(_reference_names()) >= 5:
            raise HTTPException(status_code=409, detail="At most 5 voice references; delete one first")
        name = f"{stem}_{uuid.uuid4().hex[:12]}{suffix}"
        path = _voice_path(name)
        with open(path, "xb") as out:
            out.write(contents)
    return {"name": name}


@router.get("/voice-reference", summary="List local voice references")
async def list_voice_references(session: GuestSession = Depends(get_current_session)):
    return [{"name": name} for name in _reference_names()]


@router.delete("/voice-reference", summary="Delete a local voice reference")
async def delete_voice_reference(name: str, session: GuestSession = Depends(get_current_session)):
    path = _voice_path(name)
    with _reference_lock:
        if name not in _reference_names():
            raise HTTPException(status_code=404, detail="Voice reference not found")
        os.remove(path)
    return {"name": name}


EAR_GRADES_PATH = os.path.join("processed", "ear_grades.json")


class RatingIn(BaseModel):
    name: str
    ear: Dict[str, Any] = {}


def _read_ear_grades() -> Dict[str, Any]:
    try:
        with open(EAR_GRADES_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"version": 1, "grades": []}


def _write_ear_grades(store: Dict[str, Any]) -> None:
    tmp = EAR_GRADES_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2, ensure_ascii=False)
    os.replace(tmp, EAR_GRADES_PATH)


@router.get("/ratings", summary="Read ear-grade store (Voice Lab sync)")
async def get_ratings(session: GuestSession = Depends(get_current_session)):
    """Return processed/ear_grades.json so the Lab can merge server-side
    verdicts over browser localStorage. Protected by an anonymous session token."""
    return _read_ear_grades()


@router.post("/ratings", summary="Save one ear-grade verdict (Voice Lab sync)")
async def post_rating(body: RatingIn, session: GuestSession = Depends(get_current_session)):
    """Merge one Lab verdict into processed/ear_grades.json. The item must
    already exist in the store (run scripts/grade_library.py first); the note
    is capped, defect values are validated. Returns the stored ear slot."""
    store = _read_ear_grades()
    grades = store.get("grades", [])
    entry = next((g for g in grades if g.get("name") == body.name), None)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"No graded item named '{body.name}'.")
    ear = body.ear if isinstance(body.ear, dict) else {}
    grade = ear.get("grade")
    if grade is not None and (not isinstance(grade, int) or not 0 <= grade <= 5):
        raise HTTPException(status_code=400, detail="grade must be an int 0-5.")
    keep = ear.get("keep")
    if keep is not None and keep not in (0, 1, 2, "keep", "kill"):
        raise HTTPException(status_code=400, detail="keep must be 0-2 or keep/kill.")
    defects = ear.get("defects") or {}
    if not isinstance(defects, dict) or any(
            k not in ("steadiness", "hiss", "muffled") or not isinstance(v, int)
            or not 0 <= v <= 4 for k, v in defects.items()):
        raise HTTPException(status_code=400, detail="defects must map steadiness/hiss/muffled to ints 0-4.")
    note = str(ear.get("note", ""))[:500]
    sim = ear.get("sim")
    if sim is not None and (not isinstance(sim, (int, float)) or not 0 <= sim <= 100):
        raise HTTPException(status_code=400, detail="sim must be 0-100.")
    slot = {"grade": grade if grade else None,
            "keep": ({1: "keep", 2: "kill"}.get(keep, keep) if isinstance(keep, int) else keep),
            "sim": sim, "defects": defects, "note": note, "updated": round(time.time(), 0)}
    old_updated = (entry.get("ear") or {}).get("updated", 0)
    if slot["updated"] >= old_updated:
        entry["ear"] = slot
        _write_ear_grades(store)
        logging.info(f"Backend: rating saved for '{body.name}' by session {session.id}")
    return {"name": body.name, "ear": entry["ear"]}

@router.get("/voice-lab/status", summary="Voice-lab system status (no auth, local eval page)")
async def voice_lab_status():
    """Read-only status for the local voice-lab eval page (ui/voice-lab/).

    Instantiates nothing — engine flags come from classes, hardware from
    backend/hardware.py detection, QC state from processed/voice_qc/ manifests.
    """
    from backend import hardware

    engine_classes = {
        "piper": PiperTTS,
        "piper_personal": PiperTTS,
        "piper_personal_v2": PiperTTS,
        "xtts": CoquiTTS,  # None when Coqui is uninstallable (no Windows wheels)
        "hybrid": HybridTTS,
        "omnivoice": OmniVoiceTTS,
    }
    # SANDBOX-FIX (2026-09-28): don't advertise engines whose class is None --
    # otherwise the UI offers XTTS on machines where selecting it can only fail.
    engine_classes = {k: v for k, v in engine_classes.items() if v is not None}
    engines = {
        key: {
            "cloning": bool(getattr(cls, "SUPPORTS_CLONING", False)),
            "streaming": bool(getattr(cls, "SUPPORTS_STREAMING", False)),
            "requires_speaker_wav": bool(getattr(cls, "REQUIRES_SPEAKER_WAV", False)),
        }
        for key, cls in engine_classes.items()
    }

    backends = {}
    for stage in ("stt", "mt", "tts_baseline", "tts_clone"):
        try:
            backends[stage] = hardware.detect_backend(stage)
        except Exception as e:
            backends[stage] = f"error: {e}"

    piper_dir = os.path.join("backend", "tts", "piper_models")
    try:
        piper_models = sorted(f[:-5] for f in os.listdir(piper_dir) if f.endswith(".onnx"))
    except OSError:
        piper_models = []

    qc_dir = os.path.join("processed", "voice_qc")
    qc_manifest, qc_scores = None, None
    try:
        with open(os.path.join(qc_dir, "candidates.json")) as f:
            qc_manifest = json.load(f)
    except (OSError, ValueError):
        pass
    try:
        with open(os.path.join(qc_dir, "scores.json")) as f:
            qc_scores = json.load(f)
    except (OSError, ValueError):
        pass

    return {
        "engines": engines,
        "hardware_backends": backends,
        "piper_models": piper_models,
        "qc_candidates": (qc_manifest or {}).get("candidates", []),
        "qc_scores": (qc_scores or {}).get("results", []),
        "qc_scored": qc_scores is not None,
    }

# ------------------------------------------------------------------ router catalog
from backend.catalog import infer_profile, build_catalog, load_curated, load_user_entries, plan_route, PROFILES, hardware_for_profile, CURATED_PATH, LIVE_CACHE_PATH, USER_ENTRIES_PATH

# In-memory install jobs (process lifetime). job_id -> {state, progress, current, log_tail, error, ids}
_install_jobs: dict = {}
_install_lock = __import__("threading").Lock()


def _append_job_log(job_id: str, line: str) -> None:
    with _install_lock:
        job = _install_jobs.get(job_id)
        if job is None:
            return
        tail = job["log_tail"]
        tail.append(line)
        if len(tail) > 200:
            del tail[:-200]


def _sample_inference(m: dict, mid: str) -> bool | None:
    """Run one tiny real inference on a freshly installed model. True = it worked, None = no check exists for this kind,
    raises if the model loads but cannot produce output. "Ready" is only ever reported after True."""
    source = m.get("source", {}) or {}
    stage = m.get("stage")
    if source.get("kind") == "piper" and stage == "tts":
        from piper import PiperVoice
        files = source.get("files") or {}
        rel = next((f.get("path") if isinstance(f, dict) and f.get("path") else k for k, f in files.items()
                    if str(f.get("path") if isinstance(f, dict) and f.get("path") else k).endswith(".onnx")), None)
        if not rel:
            return None
        onnx = os.path.join(REPO_ROOT, "backend", "tts", "piper_models", os.path.basename(rel))
        voice = PiperVoice.load(onnx)
        n = sum(len(getattr(c, "audio_int16_bytes", b"") or b"") for c in voice.synthesize("Test."))
        if n <= 0:
            raise RuntimeError("voice loaded but produced no audio")
        return True
    repo = (source.get("repo") or "")
    if stage == "mt" and repo.startswith("Helsinki-NLP/opus-mt-"):
        from backend.registry import instantiate
        src, tgt = repo.rsplit("opus-mt-", 1)[1].split("-", 1)
        mt = instantiate("mt", "opus-mt", model_path=os.path.join(REPO_ROOT, "ct2_models", repo.replace("/", "--")), device="cpu")
        out, _ = mt.translate("Hello, how are you?" if src == "en" else "Test.", src, tgt)
        if not out or not out.strip():
            raise RuntimeError("translation model loaded but returned nothing")
        return True
    return None


def _install_worker(job_id: str, ids: list) -> None:
    """Background download + verify + atomic move. Never runs pip."""
    import shutil
    import subprocess
    import urllib.request
    import hashlib
    from backend.catalog import load_live_cache

    def log(line: str) -> None:
        _append_job_log(job_id, line)

    def set_state(state: str, progress: float | None = None, current: str | None = None, error: str | None = None) -> None:
        with _install_lock:
            job = _install_jobs[job_id]
            job["state"] = state
            if progress is not None:
                job["progress"] = progress
            if current is not None:
                job["current"] = current
            if error is not None:
                job["error"] = error

    def _download_file(url: str, dest_path: str, md5: str | None = None) -> None:
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        tmp_path = dest_path + ".part"
        req = urllib.request.Request(url, headers={"User-Agent": "bp-gateway/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        if md5:
            h = hashlib.md5()
            with open(tmp_path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest().lower() != str(md5).lower():
                os.remove(tmp_path)
                raise ValueError(f"md5 mismatch for {os.path.basename(dest_path)}")
        os.replace(tmp_path, dest_path)

    set_state("running", 0.0, "starting")
    all_entries = load_curated() + load_live_cache() + load_user_entries()
    by_id = {m.get("id"): m for m in all_entries if m.get("id")}

    total = len(ids)
    done = 0
    for mid in ids:
        m = by_id.get(mid)
        if m is None:
            set_state("error", progress=(done / total) if total else 0, current=mid, error=f"unknown model id {mid}")
            return
        source = m.get("source", {}) or {}
        kind = source.get("kind")
        files = source.get("files") or {}
        repo = source.get("repo") or ""

        try:
            if kind == "piper":
                piper_dir = os.path.join(REPO_ROOT, "backend", "tts", "piper_models")
                downloaded = False
                for key, finfo in files.items():
                    rel_path = finfo.get("path") if isinstance(finfo, dict) and finfo.get("path") else (key if isinstance(key, str) else "")
                    if not rel_path.endswith(".onnx"):
                        continue
                    md5 = finfo.get("md5_digest") if isinstance(finfo, dict) else None
                    base_url = f"https://huggingface.co/rhasspy/piper-voices/resolve/main/{rel_path}"
                    dest_onnx = os.path.join(piper_dir, os.path.basename(rel_path))
                    log(f"download {mid} -> {dest_onnx}")
                    _download_file(base_url, dest_onnx, md5=md5)
                    try:
                        _download_file(base_url + ".json", dest_onnx + ".json")
                    except Exception as cfg_exc:
                        log(f"warn: {mid} companion .onnx.json skipped ({cfg_exc})")
                    downloaded = True
                    break
                if not downloaded:
                    log(f"skip {mid}: no .onnx path in catalog metadata")

            elif kind == "hf" and repo:
                if m.get("stage") == "mt" and repo.startswith("Helsinki-NLP/opus-mt-"):
                    log(f"converting {repo} to CTranslate2...")
                    proc = subprocess.run(
                        [sys.executable, os.path.join(REPO_ROOT, "backend", "mt", "convert_opus_mt_to_ct2.py"), "--model_name", repo],
                        cwd=REPO_ROOT,
                        capture_output=True,
                        text=True,
                        timeout=600,
                    )
                    if proc.returncode != 0:
                        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or "CT2 conversion failed")
                    log(f"converted {repo} -> ct2_models/")
                elif files:
                    for key, finfo in files.items():
                        rel = finfo.get("path") if isinstance(finfo, dict) and finfo.get("path") else (key if isinstance(key, str) else "")
                        if not rel:
                            continue
                        url = f"https://huggingface.co/{repo}/resolve/main/{rel}"
                        dest = os.path.join(REPO_ROOT, "models", mid.replace("/", "--"), os.path.basename(rel))
                        md5 = finfo.get("md5_digest") if isinstance(finfo, dict) else None
                        log(f"download {mid} ({rel}) -> {dest}")
                        _download_file(url, dest, md5=md5)
                else:
                    try:
                        from huggingface_hub import snapshot_download
                        log(f"snapshot_download {repo}...")
                        snapshot_download(repo_id=repo)
                        log(f"cached {repo} in HF Hub")
                    except ImportError:
                        url = f"https://huggingface.co/{repo}/resolve/main/model.bin"
                        dest = os.path.join(REPO_ROOT, "models", mid.replace("/", "--"), "model.bin")
                        log(f"download {mid} -> {dest}")
                        _download_file(url, dest)
            else:
                log(f"skip {mid}: kind '{kind}' requires no download")
        except Exception as exc:  # noqa: BLE001
            log(f"failed {mid}: {type(exc).__name__}: {exc}")
            set_state("error", progress=(done / total) if total else 0, current=mid, error=str(exc))
            return

        try:
            ready = _sample_inference(m, mid)
        except Exception as exc:  # noqa: BLE001
            log(f"sample inference FAILED for {mid}: {type(exc).__name__}: {exc}")
            with _install_lock:
                _install_jobs[job_id].setdefault("ready", {})[mid] = False
            set_state("error", progress=(done / total) if total else 0, current=mid, error=f"{mid} installed but failed a sample inference: {exc}")
            return
        with _install_lock:
            _install_jobs[job_id].setdefault("ready", {})[mid] = ready   # True verified, None = no check for this kind
        log(f"{mid}: {'ready (sample inference passed)' if ready else 'installed, not verified'}")

        done += 1
        set_state("running", progress=(done / total) if total else 0, current=mid)

    set_state("done", progress=1.0, current=None)


def _disk_free():
    from backend.hardware_scan import disk_free_gb
    return disk_free_gb(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _router_hardware(profile: str | None):
    """Real machine by default; a named deployment profile when asked (planning for a server)."""
    from backend.hardware_scan import scan_hardware
    disk = _disk_free()
    if profile in PROFILES:
        return hardware_for_profile(profile, disk), profile
    hw = scan_hardware()
    real = {
        "cpu_cores": hw.cpu_cores,
        "ram_gb": hw.ram_gb,
        "gpu": {"name": hw.gpu_name, "vram_gb": hw.vram_gb, "backend": hw.gpu} if hw.gpu != "cpu" else None,
        "disk_free_gb": disk,
    }
    return real, infer_profile(real)


@router.get("/hardware", summary="Detected hardware, profile, and auto-configured stack defaults")
async def router_hardware(session=Depends(get_current_session)):
    from backend.hardware_scan import scan_hardware, get_config
    hw = scan_hardware()  # live scan, not the cached auto-config
    gpu = {"name": hw.gpu_name, "vram_gb": hw.vram_gb, "backend": hw.gpu} if hw.gpu != "cpu" else None
    real = {
        "cpu_cores": hw.cpu_cores,
        "ram_gb": hw.ram_gb,
        "gpu": gpu,
        "disk_free_gb": _disk_free(),
    }
    auto = get_config()
    return {
        **real,
        "os": hw.os,
        "arch": hw.arch,
        "profile": infer_profile(real),
        "autoconfig": {
            "stt": {"engine": auto.stt.engine, "model_size": auto.stt.model_size, "device": auto.stt.device, "compute_type": auto.stt.compute_type},
            "mt": {"engine": auto.mt.engine, "device": auto.mt.device},
            "tts": {"engine": auto.tts.engine, "device": auto.tts.device},
            "max_concurrent_sessions": auto.max_concurrent_sessions,
            "notes": auto.notes,
        },
    }


@router.get("/catalog", summary="Unified model catalog: curated + live cache + user entries; ?profile= plans for another machine")
async def router_catalog(stage: str | None = None, lang: str | None = None, q: str | None = None,
                         profile: str | None = None, session=Depends(get_current_session)):
    hardware, prof = _router_hardware(profile)
    return build_catalog(hardware, stage=stage, lang=lang, q=q, profile=prof)


@router.post("/catalog/refresh", summary="Refresh live catalog from Piper + Hugging Face (offline-capable)")
async def router_catalog_refresh(session=Depends(get_current_session)):
    import urllib.request
    import json as _json
    import os

    os.makedirs(os.path.dirname(LIVE_CACHE_PATH), exist_ok=True)

    models = []
    errors = []

    from scripts.catalog_refresh import _opus_mt_pairs, _piper_voices, _whisper_repos
    for name, source in (("piper", _piper_voices), ("opus-mt", _opus_mt_pairs), ("whisper", _whisper_repos)):
        try:
            models.extend(await asyncio.to_thread(source))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    payload = {"models": models, "errors": errors, "refreshed": __import__("time").time()}
    tmp = LIVE_CACHE_PATH + ".tmp"
    os.makedirs(os.path.dirname(LIVE_CACHE_PATH), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        _json.dump(payload, f, indent=2)
    os.replace(tmp, LIVE_CACHE_PATH)

    return {"models": len(models), "errors": errors, "cache": LIVE_CACHE_PATH}


@router.get("/route/plan", summary="Best STT/MT/TTS chain for language pair, hardware, mode, and goal")
async def router_route_plan(
    src: str,
    tgt: str,
    profile: str | None = None,
    goal: str = "near_realtime",
    mode: str = "live",
    voice_clone: bool | None = None,
    provider: str | None = None,
    session=Depends(get_current_session),
):
    hardware, prof = _router_hardware(profile)
    return plan_route(
        src,
        tgt,
        hardware,
        profile=prof,
        goal=goal,
        mode=mode,
        voice_clone=voice_clone,
        preferred_provider=provider,
    )


@router.post("/models/install", summary="Start an install job for model ids")
async def router_models_install(body: dict, session=Depends(get_current_session)):
    ids = body.get("ids", []) if isinstance(body, dict) else []
    if not isinstance(ids, list) or not ids:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="ids must be a non-empty list")
    import uuid as _uuid
    job_id = _uuid.uuid4().hex
    with _install_lock:
        _install_jobs[job_id] = {"state": "queued", "progress": 0.0, "current": None, "log_tail": [], "error": None, "ids": list(ids)}
    t = __import__("threading").Thread(target=_install_worker, args=(job_id, list(ids)), daemon=True)
    t.start()
    return {"job_id": job_id}


@router.get("/jobs/{job_id}", summary="Install job status")
async def router_jobs_status(job_id: str, session=Depends(get_current_session)):
    with _install_lock:
        job = _install_jobs.get(job_id)
    if job is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="unknown job")
    return dict(job)


@router.delete("/models/{model_id}", summary="Remove an installed model (models dirs only)")
async def router_models_delete(model_id: str, session=Depends(get_current_session)):
    import shutil
    if not model_id or model_id in (".", "..") or "\\" in model_id:
        raise HTTPException(status_code=400, detail="invalid model id")
    removed = []
    for root in ("models", "ct2_models", "onnx_models", os.path.join("backend", "tts", "piper_models")):
        root_real = os.path.realpath(root)
        candidates = [model_id, model_id.replace("/", "--"), model_id.replace("/", "-")]
        for cand in candidates:
            if not cand or cand in (".", ".."):
                continue
            p = os.path.join(root, cand)
            p_real = os.path.realpath(p)
            try:
                inside = os.path.commonpath([root_real, p_real]) == root_real and p_real != root_real
            except ValueError:
                inside = False
            if not inside:
                continue
            if os.path.isdir(p):
                shutil.rmtree(p)
                removed.append(p)
            elif os.path.isfile(p):
                os.remove(p)
                removed.append(p)
    if not removed:
        raise HTTPException(status_code=404, detail="model not found in models dirs")
    return {"removed": removed}


_SELFTEST_SENTENCES = {
    "en": "Good morning, and welcome to this live demonstration.",
    "sk": "Dobré ráno a vitajte v tejto živej ukážke.",
    "cs": "Dobré ráno a vítejte v této živé ukázce.",
    "de": "Guten Morgen und willkommen zu dieser Vorführung.",
    "fr": "Bonjour et bienvenue à cette démonstration.",
    "pl": "Dzień dobry i witamy na tym pokazie.",
}


@router.post("/pipeline/selftest", summary="Speak a fixed sentence and run it through the local STT, MT and TTS")
async def router_selftest(body: Dict[str, Any], session=Depends(get_current_session)):
    src, tgt = str(body.get("src") or "en"), str(body.get("tgt") or "sk")
    if src not in _SELFTEST_SENTENCES or tgt not in _SELFTEST_SENTENCES or src == tgt:
        raise HTTPException(status_code=400, detail=f"self-test needs two different languages from {sorted(_SELFTEST_SENTENCES)}")
    key = f"selftest_{session.id}"
    loop = asyncio.get_running_loop()
    speaker = {"client_info": key, "session_config": {"target_lang": src}}  # a Piper voice speaks one language
    try:
        await _initialize_tts_models(speaker, "piper", None, None, None)
        await initialize_all_models(client_info=key, source_lang=src, target_lang=tgt, tts_model_choice="piper")
        data = active_sessions.get(key) or {}
        stt, mt, tts = data.get("stt_model"), (data.get("mt_models") or {}).get(f"{src}-{tgt}"), data.get("tts_engine")
        source_voice = speaker.get("tts_engine")
        if not (stt and mt and tts and source_voice):
            missing = [n for n, v in (("speech recognition", stt), ("translation", mt), ("voice", tts and source_voice)) if not v]
            raise HTTPException(status_code=503, detail=f"not installed for {src}-{tgt}: {', '.join(missing)}")
        wav, sr, _ = await loop.run_in_executor(None, lambda: source_voice.synthesize(_SELFTEST_SENTENCES[src], language=src))
        audio = np.asarray(wav, dtype=np.float32)
        if sr != 16000:
            audio = np.interp(np.arange(0, len(audio), sr / 16000), np.arange(len(audio)), audio).astype(np.float32)
        await loop.run_in_executor(None, lambda: stt.transcribe_audio(audio, 16000, language=src))  # load weights before timing
        t0 = time.perf_counter()
        segments, _, _ = await loop.run_in_executor(None, lambda: stt.transcribe_audio(audio, 16000, language=src))
        heard = " ".join(seg.text for seg in segments).strip()
        t1 = time.perf_counter()
        translated, _ = await loop.run_in_executor(None, lambda: mt.translate(heard, src, tgt))
        t2 = time.perf_counter()
        out, _, _ = await loop.run_in_executor(None, lambda: tts.synthesize(translated, language=tgt))
        t3 = time.perf_counter()
        if not heard or not translated or not len(out):
            raise HTTPException(status_code=500, detail=f"empty result: heard={heard!r} translated={translated!r}")
        stages = {"stt_time": round(t1 - t0, 3), "mt_time": round(t2 - t1, 3), "tts_time": round(t3 - t2, 3)}
        return {"status": "ok", "transcribed": heard, "translated": translated,
                "metrics": {**stages, "total_latency": round(sum(stages.values()), 3)}}
    finally:
        cleanup_session_models(key)
        active_sessions.pop(key, None)
        if speaker.get("tts_engine"):
            release_pooled_model("tts", speaker["session_config"]["tts_model_choice"])


@router.get("/route", summary="Current route selection from config/route.json")
async def router_route_get(session=Depends(get_current_session)):
    import os
    import json as _json
    path = os.path.join(REPO_ROOT, "config", "route.json")
    try:
        with open(path, encoding="utf-8") as f:
            return _json.load(f)
    except (OSError, ValueError):
        return {"src": "en", "tgt": "sk", "stt": None, "mt": None, "tts": None, "voice": None}


@router.post("/route", summary="Save route selection to config/route.json and sync config/gateway.json")
async def router_route_post(body: dict, session=Depends(get_current_session)):
    import json as _json
    path = os.path.join(REPO_ROOT, "config", "route.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    allowed = {"src", "tgt", "stt", "mt", "tts", "voice", "mode", "goal", "voice_clone", "provider", "strategy"}
    data = {k: v for k, v in (body or {}).items() if k in allowed}
    if "src" not in data or "tgt" not in data:
        raise HTTPException(status_code=400, detail="src and tgt are required")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        _json.dump(data, f, indent=2)
    os.replace(tmp, path)
    # Sync selection to persistent gateway config so sessions immediately pick up provider/mode/route
    gw_patch: Dict[str, Any] = {
        "route": {"source_lang": data["src"], "target_lang": data["tgt"]},
    }
    if data.get("mode"):
        gw_patch["mode"] = data["mode"]
    if data.get("goal"):
        gw_patch["goal"] = data["goal"]
    if "voice_clone" in data and isinstance(data["voice_clone"], bool):
        gw_patch["voice_clone"] = data["voice_clone"]
    if data.get("strategy") in STRATEGIES:
        gw_patch["pipeline"] = {"default_strategy": data["strategy"]}
    prov_id = data.get("provider")
    if prov_id:
        prov = get_provider(prov_id)
        if prov:
            stages = set(prov.get("stages") or [])
            gw_patch["provider"] = {
                "active_provider": prov_id,
                "stt_provider": prov_id if "stt" in stages and prov_id != "local_modular" else "local_modular",
                "mt_provider": prov_id if "mt" in stages and prov_id != "local_modular" else "local_modular",
                "tts_provider": prov_id if "tts" in stages and prov_id != "local_modular" else "local_modular",
            }
    try:
        from backend.catalog import load_live_cache, _provider_catalog_entries
        entries = load_curated() + load_live_cache() + load_user_entries() + _provider_catalog_entries()
        by_id = {m.get("id"): m for m in entries if m.get("id")}
        eng_patch: Dict[str, Any] = {}
        stt_m = by_id.get(data.get("stt"))
        if stt_m and stt_m.get("engine"):
            eng_patch["stt_engine"] = stt_m["engine"]
            if stt_m["engine"] == "faster_whisper" and stt_m["id"].startswith("faster-whisper-"):
                eng_patch["stt_model"] = stt_m["id"][len("faster-whisper-"):]
        mt_m = by_id.get(data.get("mt"))
        if mt_m and mt_m.get("engine"):
            eng_patch["mt_engine"] = mt_m["engine"]
        tts_m = by_id.get(data.get("tts"))
        if tts_m and tts_m.get("engine"):
            eng_patch["tts_engine"] = tts_m["engine"]
        if eng_patch:
            gw_patch["engines"] = eng_patch
    except Exception:
        pass
    try:
        apply_gateway_patch(gw_patch)
    except ValueError:
        pass
    return data


@router.get("/health", summary="Health check — per-stage readiness, engine in use")
async def health_check():
    """Lightweight health check for load balancers / monitoring.
    Returns per-stage readiness, engine name, and active sessions.
    No auth required — this is a public health endpoint."""
    from backend.main import active_sessions

    loaded_engines = {}
    for session_data in active_sessions.values():
        scfg = session_data.get("session_config") or {}
        if session_data.get("stt_model") is not None:
            loaded_engines.setdefault("stt", set()).add(
                scfg.get("stt_engine") or getattr(session_data["stt_model"], "provider_id", None) or type(session_data["stt_model"]).__name__
            )
        for mt_model in session_data.get("mt_models", {}).values():
            if mt_model is not None:
                loaded_engines.setdefault("mt", set()).add(
                    getattr(mt_model, "provider_id", None) or scfg.get("mt_engine") or "opus-mt"
                )
        if session_data.get("tts_engine") is not None:
            tts_name = session_data.get("tts_engine_name") or scfg.get("tts_model_choice") or "piper"
            loaded_engines.setdefault("tts", set()).add(tts_name)
        if session_data.get("vad_instance") is not None:
            loaded_engines.setdefault("vad", set()).add("webrtcvad")

    return {
        "status": "healthy",
        "active_sessions": len(active_sessions),
        "stages": {
            "stt": {"ready": "stt" in loaded_engines, "engines": sorted(loaded_engines.get("stt", []))},
            "mt": {"ready": "mt" in loaded_engines, "engines": sorted(loaded_engines.get("mt", []))},
            "tts": {"ready": "tts" in loaded_engines, "engines": sorted(loaded_engines.get("tts", []))},
            "vad": {"ready": "vad" in loaded_engines, "engines": sorted(loaded_engines.get("vad", []))},
        },
        "model_pool": get_model_pool_stats(),
        "timestamp": time.time(),
    }

@router.get("/metrics", summary="Detailed metrics — pool stats, session details, latency")
async def metrics(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Detailed metrics endpoint — requires auth.
    Returns model pool stats, per-session details, capacity."""
    from backend.utils.auth import decode_access_token
    decode_access_token(credentials.credentials)

    pool_stats = get_model_pool_stats()
    
    # Per-session detail
    sessions_detail = []
    for client_info, session_data in active_sessions.items():
        config = session_data.get("session_config", {})
        sessions_detail.append({
            "client": client_info,
            "source_lang": config.get("source_lang"),
            "target_lang": config.get("target_lang"),
            "tts_engine": config.get("tts_model_choice"),
            "stt_model": config.get("stt_model_size"),
            "has_stt": session_data.get("stt_model") is not None,
            "has_mt": bool(session_data.get("mt_models")),
            "has_tts": session_data.get("tts_engine") is not None,
            "has_vad": session_data.get("vad_instance") is not None,
        })
    
    return {
        "model_pool": pool_stats,
        "active_sessions": len(active_sessions),
        "sessions": sessions_detail,
        "capacity": {
            "stt_max": MODEL_POOL_CONFIG["stt"]["max_instances"],
            "mt_max": MODEL_POOL_CONFIG["mt"]["max_instances"],
            "tts_max": MODEL_POOL_CONFIG["tts"]["max_instances"],
        },
        "timestamp": time.time(),
    }

def get_initialized_models(client_info: str, session_config: Dict[str, Any]) -> Tuple[Optional[FasterWhisperSTT], Optional[CTranslate2MT], Optional[Any], Optional[Any], str]:
    """Returns the currently initialized model instances and current TTS choice based on session config."""
    session_data = active_sessions.get(client_info)
    if not session_data:
        logging.warning(f"Backend: Session {client_info} not found in active_sessions. Cannot retrieve models.")
        return None, None, None, None, session_config["tts_model_choice"] # Return None for models if session not found

    stt_model_instance = session_data.get("stt_model")
    main_mt_model = session_data["mt_models"].get(f"{session_config['source_lang']}-{session_config['target_lang']}")
    vad_instance = session_data.get("vad_instance")
    
    tts_model_instance = session_data.get("tts_engine") if session_data.get("tts_engine_name") == session_config["tts_model_choice"] else None

    return stt_model_instance, main_mt_model, tts_model_instance, vad_instance, session_config["tts_model_choice"]

# --- Core Speech Processing Pipeline ---
_session_log_files: Dict[str, Any] = {}
_session_stems: Dict[str, str] = {}
_session_chunk_n: Dict[str, int] = {}

def _log_stt_chunk(client_info: str, audio: np.ndarray, info: Dict[str, Any]):
    """BP_LOG_SESSIONS=1: save the exact audio the recogniser received (16 kHz WAV, processed/sessions/<stem>_chunks/NNN.wav) and log the raw
    recogniser output next to it, so a wrong transcript can be replayed offline with any engine instead of guessed at. Never raises."""
    if os.environ.get("BP_LOG_SESSIONS") != "1":
        return
    try:
        stem = _session_stems.get(client_info)
        if not stem:
            return
        n = _session_chunk_n[client_info] = _session_chunk_n.get(client_info, 0) + 1
        d = os.path.join("processed", "sessions", f"{stem}_chunks")
        os.makedirs(d, exist_ok=True)
        import soundfile as sf
        sf.write(os.path.join(d, f"{n:03d}.wav"), np.asarray(audio, dtype=np.float32), AUDIO_SAMPLE_RATE)
        _log_session_event(client_info, {"type": "stt_chunk", "chunk": n, "audio_s": round(len(audio) / AUDIO_SAMPLE_RATE, 3), **info})
    except Exception as e:
        logging.warning(f"Backend: stt chunk log failed (non-fatal): {e}")

def _session_stem(client_info: str) -> str:
    stem = _session_stems.get(client_info)
    if not stem:
        safe = "".join(c if c.isalnum() else "_" for c in (client_info or "unknown"))
        stem = _session_stems[client_info] = f"{time.strftime('%Y%m%d-%H%M%S')}_{safe}"
    return stem

_session_full_audio: Dict[str, Any] = {}

def _log_session_audio(client_info: str, audio: np.ndarray):
    """BP_LOG_SESSIONS=1: the whole microphone stream as received (16 kHz float32, pauses included) -> processed/sessions/<stem>_full.wav at
    session end, so every segmentation strategy can be replayed offline on the identical recording. Never raises."""
    if os.environ.get("BP_LOG_SESSIONS") != "1":
        return
    try:
        f = _session_full_audio.get(client_info)
        if f is None:
            os.makedirs(os.path.join("processed", "sessions"), exist_ok=True)
            f = _session_full_audio[client_info] = open(os.path.join("processed", "sessions", f"{_session_stem(client_info)}_full.f32"), "ab")
        f.write(np.asarray(audio, dtype=np.float32).tobytes())
    except Exception as e:
        logging.warning(f"Backend: full-audio log failed (non-fatal): {e}")

def _close_session_audio(client_info: str):
    f = _session_full_audio.pop(client_info, None)
    if f is None:
        return
    try:
        path = f.name; f.close()
        import soundfile as sf
        raw = np.fromfile(path, dtype=np.float32)
        sf.write(path[:-4] + ".wav", raw, AUDIO_SAMPLE_RATE); os.remove(path)
    except Exception as e:
        logging.warning(f"Backend: full-audio close failed (non-fatal): {e}")

def _log_session_event(client_info: str, event: Dict[str, Any]):
    """Append-only JSONL log per WebSocket session (transcripts, translations,
    captions, latencies) for later accuracy review. Never raises — logging must
    not break the pipeline. Files: processed/sessions/<stamp>_<client>.jsonl
    Opt-in (BP_LOG_SESSIONS=1): transcripts of meetings are personal data, so nothing is written by default."""
    if os.environ.get("BP_LOG_SESSIONS") != "1":
        return
    try:
        f = _session_log_files.get(client_info)
        if f is None or f.closed:
            os.makedirs(os.path.join("processed", "sessions"), exist_ok=True)
            f = open(os.path.join("processed", "sessions", f"{_session_stem(client_info)}.jsonl"), "a", encoding="utf-8")  # SANDBOX-FIX (2026-09-28): explicit UTF-8 -- stock Windows consoles default to cp1252 and any Slovak diacritic (č/š/ž) killed the write
            _session_log_files[client_info] = f
        f.write(json.dumps({"ts": time.time(), **event}, ensure_ascii=False) + "\n")
        f.flush()
    except Exception as e:
        logging.warning(f"Backend: session log write failed (non-fatal): {e}")

def _queue_pre_vad_audio(audio, queue, pending, threshold_met):
    """Admit each sample once; a disabled RMS gate must not add latency."""
    if threshold_met or SILENCE_RMS_THRESHOLD <= 0:
        queue.extend(audio)
        return True
    pending.extend(audio)
    if len(pending) < int(AUDIO_SAMPLE_RATE * PRE_VAD_BUFFER_DURATION):
        return False
    buffered = np.nan_to_num(np.asarray(pending, dtype=np.float32),
                             nan=0.0, posinf=0.0, neginf=0.0)
    admitted = bool(np.sqrt(np.mean(buffered ** 2)) > SILENCE_RMS_THRESHOLD)
    if admitted:
        queue.extend(buffered)
    pending.clear()
    return admitted


def _stt_prompt(session_data) -> Optional[str]:
    """Pack vocabulary prompt + the tail of the previous transcription: fragments cut at pauses lose their left context,
    which is where "live demonstration" became "live to Messiah". OFF by default (BP_STT_CONTEXT=1 enables): the first live test with it on produced a repetition loop and a credits hallucination; unproven until A/B-tested."""
    base = session_data.get("language_pack", {}).get("stt", {}).get("initial_prompt") or ""
    tail = (session_data.get("last_transcription_text") or "")[-160:].strip() if os.environ.get("BP_STT_CONTEXT", "0") == "1" else ""
    return (f"{base} {tail}".strip()) or None


async def _send_fragment_audio(session_data, audio, sample_rate, utterance, send, crossfade_ms, lead_s=0.0):
    """Send the body now; retain only an overlap tail for at most 150 ms.

    Each pending tail owns its sender (including Stop/generation checks). A timer
    releases an isolated tail even if no more text or audio ever arrives.
    """
    lock = session_data.setdefault("audio_join_lock", asyncio.Lock())
    async with lock:
        timer = session_data.pop("audio_join_timer", None)
        if timer is not None:
            timer.cancel()
        previous = session_data.pop("audio_join_tail", None)
        now = time.perf_counter()
        audio = np.asarray(audio)
        overlap = 0
        if crossfade_ms > 0:
            audio = _prosody.fade_fragment(audio, sample_rate)
        if lead_s > 0:
            audio = np.concatenate((np.zeros(int(sample_rate * lead_s), dtype=audio.dtype), audio))
        if previous is not None:
            tail, rate, key, arrived, sender = previous
            if (crossfade_ms > 0 and rate == sample_rate and key == utterance
                    and now - arrived < 0.150 and lead_s < 0.150):
                overlap = min(len(tail), len(audio), round(sample_rate * crossfade_ms / 1000))
                audio = _prosody.crossfade_audio(tail, audio, sample_rate, crossfade_ms)
            else:
                await sender(_prosody.fade_fragment(tail, rate, fade_in_ms=0, fade_out_ms=len(tail) * 1000 / rate), rate)
        if crossfade_ms <= 0:
            await send(audio, sample_rate)
            return 0.0
        n = min(len(audio), round(sample_rate * crossfade_ms / 1000))
        if len(audio) > n:
            await send(audio[:-n], sample_rate)
        if n:
            pending = (audio[-n:].copy(), sample_rate, utterance, now, send)
            session_data["audio_join_tail"] = pending

            async def release_tail():
                await asyncio.sleep(0.150)
                async with lock:
                    if session_data.get("audio_join_tail") is pending:
                        session_data.pop("audio_join_tail")
                        session_data.pop("audio_join_timer", None)
                        await send(_prosody.fade_fragment(pending[0], sample_rate, fade_in_ms=0,
                                                         fade_out_ms=crossfade_ms), sample_rate)

            session_data["audio_join_timer"] = asyncio.create_task(release_tail())
        return overlap / sample_rate


async def _send_fragment_lag_trace(websocket, trace):
    """One trace per fragment, at first successful audio send or terminal no-audio result."""
    if trace is None or trace["sent"]:
        return
    trace["sent"] = True
    payload = build_lag_trace(**trace["values"])
    try:
        await websocket.send_text(json.dumps(payload))
    except Exception as exc:
        logging.debug("Lag trace send failed: %s", exc)
    if os.environ.get("BP_LOG_SESSIONS") == "1":
        try:
            os.makedirs(os.path.join("processed", "sessions"), exist_ok=True)
            with open(os.path.join("processed", "sessions", "lag_trace.jsonl"), "a", encoding="utf-8") as log:
                log.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except OSError as exc:
            logging.warning("Lag trace log failed (non-fatal): %s", exc)


async def _process_speech_segment_pipeline(
    websocket: WebSocket, audio_segment_np: np.ndarray, segment_start_time: float, is_final: bool = True,
    session_config: Dict[str, Any] = None, # Add session_config parameter
    tts_seq: Optional[int] = None,  # emission order: TTS of segment N may not start before segment N-1 finished
    pretranscribed: Optional[str] = None,  # incremental mode: text already agreed by the streaming transcriber, skip STT
    source_span: Optional[tuple] = None,  # stream-clock (start_s, end_s) of the source words, reported to clients
    source_onset_time: Optional[float] = None,  # server-clock first source sample of this utterance
    lag_trace=None
):
    """Processes a detected speech segment: STT -> MT -> TTS -> Send audio."""
    if session_config is None:
        logging.error("Backend: _process_speech_segment_pipeline called without session_config.")
        return

    loop = asyncio.get_event_loop()

    source_lang = session_config["source_lang"]
    target_lang = session_config["target_lang"]
    tts_model_choice = session_config["tts_model_choice"]
    vad_enabled = session_config["vad_enabled"]
    speaker_wav_path = session_config["speaker_wav_path"]
    speaker_text = session_config["speaker_text"]
    speaker_lang = session_config["speaker_lang"]

    if audio_segment_np.size == 0:
        logging.warning(f"Backend: Received empty audio segment (Final: {is_final}). Skipping processing.")
        return

    logging.debug(f"Backend: Audio segment size for STT: {audio_segment_np.size} samples ({audio_segment_np.size/AUDIO_SAMPLE_RATE:.2f}s). Final: {is_final}")
    logging.info(
        f"Backend: Processing speech segment (Final: {is_final}). Session Config: source_lang={source_lang}, target_lang={target_lang}, TTS choice={tts_model_choice}, VAD enabled: {vad_enabled}, Speaker: {speaker_wav_path}"
    )
    # _save_audio_segment_for_debug(audio_segment_np, "stt_input", is_final) # Removed for less clutter

    client_info = f"{websocket.client.host}:{websocket.client.port}" if websocket.client else "unknown:unknown"
    _log_session_event(client_info, {"type": "session_config", "dir": "in",
        "source_lang": source_lang, "target_lang": target_lang,
        "tts_model_choice": tts_model_choice, "speaker_wav_path": speaker_wav_path,
        "strategy": (session_config or {}).get("strategy"), "stream_chunks": (session_config or {}).get("stream_chunks", STREAM_CHUNKS),
        "incremental": (session_config or {}).get("incremental"), "silence_s": (session_config or {}).get("vad_silence_timeout_s"),
        "max_segment_s": (session_config or {}).get("vad_max_segment_s")})
    session_data = active_sessions.get(client_info)
    if not session_data:
        logging.error(f"Backend: Session {client_info} not found in active_sessions. Cannot process speech segment.")
        # Do not send message if session is not found, as websocket might be closed
        return

    capture_generation = session_data.get("capture_generation", 0)

    first_audio_sent_time = None

    # Helper to safely send messages
    async def safe_send(message_type: str, payload: Dict[str, Any], is_bytes: bool = False):
        nonlocal first_audio_sent_time
        if (not session_data.get("capture_active", True)
                or session_data.get("capture_generation", 0) != capture_generation):
            return
        # Check if the WebSocket is still connected before sending
        if websocket.client_state == WebSocketState.DISCONNECTED:
            logging.debug(f"Backend: WebSocket for {websocket.scope['client'][0]}:{websocket.scope['client'][1]} is disconnected. Skipping send of {message_type}.")
            return
        try:
            if is_bytes:
                await websocket.send_bytes(payload)
                if first_audio_sent_time is None:
                    first_audio_sent_time = time.perf_counter()
                    if lag_trace is not None:
                        lag_trace["values"]["playback_at"] = first_audio_sent_time
                        await _send_fragment_lag_trace(websocket, lag_trace)
                _log_session_event(client_info, {"type": message_type, "dir": "out",
                    "bytes": len(payload) if hasattr(payload, "__len__") else -1})
            else:
                await websocket.send_text(json.dumps(payload))
                if message_type != "tts_audio":
                    _log_session_event(client_info, {"dir": "out", **payload})
        except websockets.exceptions.ConnectionClosedOK:
            logging.info(f"Backend: WebSocket connection already closed for {websocket.scope['client'][0]}:{websocket.scope['client'][1]}. Skipping send of {message_type}.")
        except Exception as e:
            logging.error(f"Backend: Error sending {message_type} to client {websocket.scope['client'][0]}:{websocket.scope['client'][1]}: {e}")

    stt_model_instance = session_data.get("stt_model")
    mt_models_for_session = session_data.get("mt_models", {})
    tts_engine = session_data.get("tts_engine") if session_data.get("tts_engine_name") == tts_model_choice else None

    # T046: STT+MT run under the session's model-call lock, NOT cancelled by a new speech-start
    # (see barge-in trigger below) — these calls are cheap (sub-2s) and produce real text output
    # that a naive "cancel on any new speech" rule was found (live-tested) to silently drop for
    # ordinary back-to-back sentences in continuous speech, not just deliberate interruptions.
    # The lock also prevents two tasks from concurrently calling the same per-session model
    # instance from different executor threads, which create_task (T043) makes possible for the
    # first time in this codebase — untested for thread-safety, so serialize rather than assume.
    # Fragments from the incremental transcriber only need MT: a separate lock keeps them from queueing
    # behind the next incremental STT step (which shares the STT model and runs every ~0.7 s).
    pipeline_lock = session_data.setdefault("mt_call_lock", asyncio.Lock()) if pretranscribed is not None else session_data["model_call_lock"]
    async with pipeline_lock:
        # --- STT ---
        websocket.timestamps["stt_start"].append(time.perf_counter())
        stt_start_time = time.perf_counter()
        # Use the session-specific STT model
        if pretranscribed is not None:
            transcribed_segments, stt_time, detected_source_lang = [], 0.0, None
        elif hasattr(stt_model_instance, "open_stream"):
            # Streaming STT engines (Nemotron, whisper_streaming) expose open_stream/stream_feed,
            # not transcribe_audio. The implementation is single-cycle per stream
            # (open -> feed final -> drain done -> read loop ends), so open a fresh stream
            # per segment rather than caching one across segments.
            st = await loop.run_in_executor(None, stt_model_instance.open_stream,
                                            None if source_lang == "auto" else source_lang)
            words = await loop.run_in_executor(None, stt_model_instance.stream_feed, st, audio_segment_np, True)
            transcribed_segments = [_STTSegment(w[0], w[1], w[2]) for w in (words or []) if w]
            stt_time = 0.0
            detected_source_lang = None
        else:
            # Short segments (< 1.5s): Whisper's VAD tends to kill them as silence.
            # Use vad_filter=False for short segments, True for long ones.
            segment_dur_s = audio_segment_np.size / AUDIO_SAMPLE_RATE
            use_vad_filter = segment_dur_s >= 1.5
            transcribed_segments, stt_time, detected_source_lang = await loop.run_in_executor(
                None,
                lambda: stt_model_instance.transcribe_audio(
                    audio_segment_np,
                    AUDIO_SAMPLE_RATE,
                    language=None if source_lang == "auto" else source_lang,
                    vad_filter=use_vad_filter,
                    initial_prompt=_stt_prompt(session_data),
                ),
            )
        if source_lang == "auto" and detected_source_lang:
            session_config["source_lang"] = detected_source_lang # Update session config with detected language
            logging.info(f"Backend: Session {client_info}: Source language detected as: {session_config['source_lang']}")
        stt_end_time = time.perf_counter()
        websocket.timestamps["stt_end"].append(stt_end_time)
        stt_total_time = stt_end_time - stt_start_time
        input_to_stt_latency = stt_end_time - segment_start_time # Calculate input->STT latency
        transcribed_text = " ".join([s.text for s in transcribed_segments]) if transcribed_segments else ""
        if pretranscribed is not None:
            transcribed_text = pretranscribed
        else:
            _log_stt_chunk(client_info, audio_segment_np, {
                "engine": type(stt_model_instance).__name__, "lang": source_lang, "text": transcribed_text.strip(), "stt_s": round(stt_total_time, 3),
                "raw": getattr(stt_model_instance, "last_raw", None), "prompt": _stt_prompt(session_data), "is_final": is_final})
        logging.info(f"Backend: Session {client_info}: STT completed. Transcribed: {_log_text(transcribed_text)} (Detected Lang: {detected_source_lang}). Time: {stt_total_time:.2f}s. Input->STT Latency: {input_to_stt_latency:.2f}s")

        # Filter out transcriptions that are just periods/punctuation (background noise artifacts)
        cleaned_text = transcribed_text.strip().replace('.', '').replace(',', '').replace('!', '').replace('?', '').strip()
        if not cleaned_text:
            logging.info(f"Backend: Session {client_info}: Transcription contains only punctuation (likely background noise). Skipping translation and TTS.")
            return

        if pretranscribed is None and _stt_guards.should_drop(transcribed_text, audio_segment_np.size / AUDIO_SAMPLE_RATE):
            logging.info(f"Backend: Session {client_info}: dropped likely hallucination ({len(transcribed_text.strip())} chars, chunk {audio_segment_np.size / AUDIO_SAMPLE_RATE:.2f}s).")
            return

        # Room mode: hand the recognised phrase to every listener language of this speaker's room (one translation + one voice per language).
        _rid = session_config.get("room_id")
        if _rid:
            _r = _room.get_room(_rid, create=False)
            if _r and _r.listeners:
                _r.src_lang = source_lang
                _r.publish(transcribed_text.strip(), source_lang, onset=segment_start_time - audio_segment_np.size / AUDIO_SAMPLE_RATE,
                           stt_engine=type(stt_model_instance).__name__, voice_ref=speaker_wav_path)

        # Track last non-empty transcription for promoting to final if the tail segment is too short
        session_data["last_transcription_text"] = transcribed_text

        if not transcribed_text.strip():
            logging.warning(f"Backend: Session {client_info}: STT produced no meaningful text for segment (Final: {is_final}). Skipping translation and TTS.")
            await safe_send("transcription_result", {"type": "transcription_result", "transcribed": "", "is_final": is_final, "metrics": {"stt_time": stt_total_time}})
            return
        await safe_send("transcription_result", {"type": "transcription_result", "transcribed": transcribed_text, "is_final": is_final, "metrics": {"stt_time": stt_total_time}, "source_span": list(source_span) if source_span else None})

        # --- MT ---
        translated_text = transcribed_text
        mt_total_time = 0.0
        if source_lang != target_lang:
            websocket.timestamps["mt_start"].append(time.perf_counter())
            main_mt_model = mt_models_for_session.get(f"{source_lang}-{target_lang}")
            if main_mt_model is None:
                logging.warning(f"WARNING: Session {client_info}: MT model for {source_lang}-{target_lang} not initialized. Skipping translation.")
                await safe_send("error", {"type": "error", "message": f"MT model for {source_lang}-{target_lang} not initialized. Skipping translation."})
                return
            mt_start_time = time.perf_counter()
            from backend.providers import ProviderReplyError
            try:
                if pretranscribed is not None:   # already inside mt_call_lock
                    translated_text, _ = await loop.run_in_executor(None, lambda: main_mt_model.translate(transcribed_text, source_lang, target_lang))
                else:   # one translator instance: never two executor threads at once
                    async with session_data.setdefault("mt_call_lock", asyncio.Lock()):
                        translated_text, _ = await loop.run_in_executor(None, lambda: main_mt_model.translate(transcribed_text, source_lang, target_lang))
            except ProviderReplyError as e:   # never speak the source text as if it were the translation
                logging.error(f"Backend: Session {client_info}: {e}")
                await safe_send("error", {"type": "error", "message": f"Translation failed: {e}"})
                return
            mt_total_time = time.perf_counter() - mt_start_time
            websocket.timestamps["mt_end"].append(time.perf_counter())
        else:
            logging.info(f"Backend: Session {client_info}: Source and target languages are the same ({source_lang}). Skipping machine translation.")
        logging.info(f"Backend: Session {client_info}: MT completed for {source_lang}-{target_lang}. Translated: {_log_text(translated_text)}. Time: {mt_total_time:.2f}s")

        if lag_trace is not None and source_lang != target_lang:
            lag_trace["values"]["mt_s"] = mt_total_time
        if not translated_text:
            logging.warning(f"Backend: Session {client_info}: MT produced no translated text for {_log_text(transcribed_text)} (Final: {is_final}). Skipping TTS.")
            await safe_send("translation_result", {"type": "translation_result", "translated": "", "is_final": is_final, "metrics": {"mt_time": mt_total_time}})
            return

        # Runaway guard: one VAD segment cannot carry more speech than ~22 chars per source second. A decoding loop upstream
        # ("1-1-1-...") once became 35 s of TTS and stalled the whole queue (2026-11-07 live replay).
        _src_s = audio_segment_np.size / AUDIO_SAMPLE_RATE
        if len(translated_text) > max(120, 22 * _src_s + 40):
            logging.warning(f"Backend: Session {client_info}: translation of {len(translated_text)} chars for {_src_s:.2f}s of audio looks like a decoding loop; dropping it before TTS.")
            return

        # Send translation result to frontend
        await safe_send("translation_result", {"type": "translation_result", "translated": translated_text, "is_final": is_final, "metrics": {"mt_time": mt_total_time}})
    # model_call_lock released here — TTS below runs unlocked, is the only phase barge-in cancels.

    # Emit in segment order: STT/MT are FIFO under model_call_lock, but TTS runs unlocked, so a short
    # later segment could otherwise interleave its audio ahead of a longer earlier one.
    order_wait_s = 0.0   # time this piece's voice waited for the previous piece's voice to finish (one share of the lag)
    if tts_seq:
        _ow0 = time.perf_counter()
        events = session_data.setdefault("tts_events", {})
        previous = events.setdefault(tts_seq - 1, asyncio.Event())
        try:
            await asyncio.wait_for(previous.wait(), timeout=20.0)   # a hung earlier segment must not mute the session
        except asyncio.TimeoutError:
            logging.warning(f"Backend: Session {client_info}: segment {tts_seq - 1} did not finish in 20 s; not waiting further.")
        events.pop(tts_seq - 1, None)
        order_wait_s = time.perf_counter() - _ow0

    # --- TTS ---
    # Standard non-streaming synthesis (Piper or fallback)
    logging.info(f"Backend: Session {client_info}: Starting TTS synthesis...")

    # Check for speaker_wav_path requirement for engines that have no generic-voice fallback
    # (declared per-engine via REQUIRES_SPEAKER_WAV in backend/tts/*.py, not hardcoded per name)
    if tts_engine is not None and getattr(tts_engine, "REQUIRES_SPEAKER_WAV", False) and not speaker_wav_path:
        logging.warning(f"Backend: Session {client_info}: '{tts_model_choice}' requires a speaker voice but none was provided. Sending error to client.")
        await safe_send("error", {"type": "error", "message": f"'{tts_model_choice}' requires a selected voice. Please choose or record one."})
        return

    # --- TTS ---
    websocket.timestamps["tts_start"].append(time.perf_counter())
    tts_start_time = time.perf_counter()
    if lag_trace is not None:
        lag_trace["values"]["tts_started_at"] = tts_start_time

    audio_wav = None
    sample_rate = None
    tts_total_time = 0.0

    if tts_engine is None:
        logging.warning(f"Backend: Session {client_info}: Selected TTS model '{tts_model_choice}' not initialized or invalid. No TTS will be performed.")
        await safe_send("error", {"type": "error", "message": f"TTS model '{tts_model_choice}' not ready or invalid. No TTS output."})
        return

    # Some engines can't synthesize a requested language directly and proxy through a
    # supported one instead (e.g. XTTS has no native Slovak -> uses Czech). Declared per-engine
    # via LANGUAGE_OVERRIDES, not hardcoded here.
    tts_lang = getattr(tts_engine, "LANGUAGE_OVERRIDES", {}).get(target_lang, target_lang)
    if tts_lang != target_lang:
        logging.info(f"Backend: Session {client_info}: '{tts_model_choice}' using '{tts_lang}' as a proxy for '{target_lang}'.")

    prosody_on = _prosody.ENABLED and getattr(tts_engine, "SUPPORTS_PROSODY", False)
    sched = session_data.setdefault("prosody_sched", _prosody.PlayoutScheduler()) if prosody_on else None
    follower = session_data.setdefault("prosody_rate", _prosody.RateFollower()) if prosody_on else None
    xfade_ms = float(session_config.get("xfade_ms", os.environ.get("BP_XFADE_MS", "60")))
    xfade_ms = min(80.0, max(40.0, xfade_ms)) if xfade_ms > 0 else 0.0
    # Piper chunks are independent phrase syntheses. Native streaming engines must
    # not lose 60 ms at each internal codec/model chunk boundary.
    if not isinstance(tts_engine, PiperTTS):
        xfade_ms = 0.0
    utterance = (capture_generation, source_onset_time if source_onset_time is not None else segment_start_time,
                 target_lang, tts_model_choice, speaker_wav_path)
    previous_piece = session_data.get("tts_previous_piece")
    continuation = (xfade_ms > 0 and pretranscribed is not None and previous_piece is not None
                    and previous_piece[0] == utterance and not previous_piece[1].rstrip().endswith((".", "!", "?", ",", ";", ":")))
    prosody_kwargs = {"length_scale": follower.scale, "pauses": True} if prosody_on else {}

    sent_audio_s = 0.0

    async def send_audio(samples, rate):
        nonlocal sent_audio_s
        sent_audio_s += len(samples) / rate
        audio_buffer = io.BytesIO()
        sf.write(audio_buffer, samples, rate, format="WAV")
        await safe_send("tts_audio", audio_buffer.getvalue(), is_bytes=True)

    if getattr(tts_engine, "SUPPORTS_STREAMING", False):
        logging.info(f"Backend: Session {client_info}: Starting streaming TTS synthesis with '{tts_model_choice}'...")
        queue = asyncio.Queue()

        stream_audio_s = 0.0

        def run_streaming_tts():
            try:
                # synthesize_stream yields numpy arrays
                for chunk in tts_engine.synthesize_stream(
                    text=translated_text,
                    language=tts_lang,
                    speaker_wav_path=speaker_wav_path,
                    **prosody_kwargs
                ):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
                loop.call_soon_threadsafe(queue.put_nowait, None) # Sentinel
            except Exception as e:
                logging.error(f"Backend: Error in '{tts_model_choice}' streaming thread: {e}")
                loop.call_soon_threadsafe(queue.put_nowait, None)

        # Run the blocking generator in a separate thread
        threading.Thread(target=run_streaming_tts, daemon=True).start()

        chunk_count = 0
        stream_sample_rate = getattr(tts_engine, "sample_rate", 24000)
        while True:
            chunk = await queue.get()
            if chunk is None:
                break

            chunk_count += 1
            stream_audio_s += len(chunk) / stream_sample_rate
            lead_s = 0.0
            if prosody_on and chunk_count == 1:
                # Mirror the speaker's pause before this segment: pad silence so the onset-to-onset spacing is kept.
                # Reported onsets are None for most segments and span a whole utterance for finals, so they cannot drive the
                # scheduler (found 2026-11-07: 4 of 22 segments had one). Use when THIS audio started: dispatch time minus its length.
                chunk_onset = segment_start_time - audio_segment_np.size / AUDIO_SAMPLE_RATE
                lead_s = sched.lead_silence(chunk_onset, time.perf_counter(), continuation=continuation)
                if lead_s > 0:
                    logging.info(f"Backend: Session {client_info}: prosody lead silence {lead_s:.2f}s")
            stream_audio_s -= await _send_fragment_audio(
                session_data, chunk, stream_sample_rate, utterance, send_audio, xfade_ms, lead_s=lead_s)

        if chunk_count:
            session_data["tts_previous_piece"] = (utterance, transcribed_text)
        if prosody_on and chunk_count:
            sched.committed(stream_audio_s)
            _src_dur = (source_span[1] - source_span[0]) if source_span and len(source_span) == 2 else audio_segment_np.size / AUDIO_SAMPLE_RATE   # incremental fragments carry no audio (1 zero sample): the pace follower used 0 s and never ran (62 of 62 log lines, 2026-11-09)
            scale = follower.update(_src_dur, stream_audio_s)
            logging.info(f"Backend: Session {client_info}: prosody rate: source {_src_dur:.2f}s vs tts {stream_audio_s:.2f}s -> length_scale {scale:.2f}")

        tts_total_time = time.perf_counter() - tts_start_time
        logging.info(f"Backend: Session {client_info}: Streaming TTS completed. Time: {tts_total_time:.2f}s. Chunks: {chunk_count}")

    else:
        logging.info(f"Backend: Session {client_info}: Starting TTS synthesis with '{tts_model_choice}'...")
        audio_wav, sample_rate, tts_latency = await loop.run_in_executor(
            None,
            lambda: tts_engine.synthesize(translated_text, language=tts_lang, speaker_wav_path=speaker_wav_path)
        )
        tts_total_time = time.perf_counter() - tts_start_time

    if audio_wav is not None and sample_rate is not None:
        # Ensure audio_wav is a numpy array
        if torch is not None and isinstance(audio_wav, torch.Tensor):
            audio_wav = audio_wav.cpu().numpy()
        
        await _send_fragment_audio(session_data, audio_wav, sample_rate, utterance, send_audio, xfade_ms)
        session_data["tts_previous_piece"] = (utterance, transcribed_text)
    elif not getattr(tts_engine, "SUPPORTS_STREAMING", False):
        # T045: this used to hardcode `!= "xtts"` (the only streaming engine at the time) — now
        # piper/hybrid also stream (audio already sent chunk-by-chunk above, audio_wav staying
        # None is expected for them, not an error). Generalized to the same SUPPORTS_STREAMING
        # flag the dispatch above already uses, instead of a second hardcoded engine-name check
        # that silently drifts out of sync with it (confirmed live: the old check fired a false
        # "TTS model not ready" error on every successful piper/hybrid streaming synthesis).
        logging.warning(f"Backend: Session {client_info}: {tts_model_choice} TTS model not initialized or produced no audio. No TTS will be performed for {_log_text(translated_text)}.")
        await safe_send("error", {"type": "error", "message": f"{tts_model_choice} TTS model not ready or invalid. No TTS output."})
        return
    if lag_trace is not None and first_audio_sent_time is not None:
        end_payload = build_lag_trace_end(
            emitted_at=lag_trace["values"].get("emitted_at"), stream_origin=lag_trace["values"].get("stream_origin"),
            playback_at=first_audio_sent_time, audio_s=sent_audio_s)
        try:
            await websocket.send_text(json.dumps(end_payload))
        except Exception as exc:
            logging.debug("Lag trace end send failed: %s", exc)
    websocket.timestamps["tts_end"].append(time.perf_counter()) # Corrected to log end time
    logging.info(f"Backend: Session {client_info}: TTS completed. Time: {tts_total_time:.2f}s")

    metrics_payload = {"stt_time": stt_total_time, "mt_time": mt_total_time, "tts_time": tts_total_time, "input_to_stt_latency": input_to_stt_latency}
    metrics_payload["onset_to_first_audio_s"] = (
        first_audio_sent_time - source_onset_time
        if first_audio_sent_time is not None and source_onset_time is not None else None)
    metrics_payload["source_onset_time"] = source_onset_time
    metrics_payload["order_wait_s"] = round(order_wait_s, 3)
    metrics_payload["tts_first_audio_s"] = round(first_audio_sent_time - tts_start_time, 3) if first_audio_sent_time is not None else None
    logging.info(f"LAGPARTS stt={stt_total_time:.2f} mt={mt_total_time:.2f} order_wait={order_wait_s:.2f} tts_first={metrics_payload['tts_first_audio_s']} tts_total={tts_total_time:.2f}")   # with `INCR emit: hold=` one grep shows where a piece's lag went
    metrics_payload["first_audio_sent_time"] = first_audio_sent_time
    if is_final:
        metrics_payload["total_latency"] = stt_total_time + mt_total_time + tts_total_time
        logging.info(f"Backend: Sending final_metrics: {metrics_payload}")
    else:
        logging.debug(f"Backend: Sending streaming metrics: {metrics_payload}")
    await safe_send("final_metrics", {"type": "final_metrics", "metrics": metrics_payload, "is_final": is_final})

# T043: fire-and-forget wrapper so audio capture (the main receive loop) never blocks on
# translation. Cancellation (T046 barge-in) unwinds cleanly here instead of crashing or leaving
# an unretrieved-exception warning. NOTE (verified live, see documentation/realtime_pipeline_rearchitecture_2026-08-22.md):
# cancelling a task that's currently awaiting a run_in_executor() call (STT/MT/non-streaming TTS)
# does not preempt that specific blocking call — asyncio defers the CancelledError until that
# call returns, then stops before the next stage/send. Worst-case barge-in lag is bounded by
# whichever single stage is in flight, not the whole pipeline. Real numbers in the doc above.
async def _run_pipeline_task(websocket, audio_segment_np, segment_start_time, is_final, session_config, client_info, pretranscribed=None, source_span=None, source_onset_time=None, lag_trace=None):
    # T044: every real (SILENCE_TIMEOUT-triggered) segment resets the captioner's buffer, so its
    # partials don't bleed across utterance boundaries. All call sites now funnel through here,
    # so one reset call covers every trigger point instead of duplicating it at each of them.
    session_data = active_sessions.get(client_info)
    if session_data is None or not session_data.get("capture_active", True):
        return
    generation = session_data.get("capture_generation", 0)
    task = asyncio.current_task()
    tasks = session_data.setdefault("pipeline_tasks", set())
    tasks.add(task)
    seq = session_data.get("tts_next_seq", 0)
    session_data["tts_next_seq"] = seq + 1
    if session_data.get("captioner") is not None:
        try:
            session_data["captioner"].reset()
        except Exception as e:
            logging.error(f"Backend: Session {client_info}: captioner reset error (non-fatal): {e}")
    try:
        if session_data.get("capture_generation", 0) != generation:
            return
        await _process_speech_segment_pipeline(websocket, audio_segment_np, segment_start_time, is_final=is_final, session_config=session_config, tts_seq=seq, pretranscribed=pretranscribed, source_span=source_span, source_onset_time=source_onset_time, lag_trace=lag_trace)
    except asyncio.CancelledError:
        logging.info(f"Backend: Session {client_info}: Pipeline task cancelled (superseded by new speech).")
    except Exception as e:
        logging.error(f"Backend: Session {client_info}: Unhandled error in pipeline task: {e}")
    finally:
        tasks.discard(task)
        session_data.setdefault("tts_events", {}).setdefault(seq, asyncio.Event()).set()
        if (session_data.get("capture_active", True)
                and session_data.get("capture_generation", 0) == generation):
            await _send_fragment_lag_trace(websocket, lag_trace)

# T044: fire-and-forget per audio chunk. Bounded to one in-flight feed() at a time via
# captioner_lock — a chunk is dropped, never queued, if the previous call hasn't returned yet, so
# this can never build backlog the way the old always-full-pipeline streaming path did.
# ---- Incremental (simultaneous) mode ------------------------------------------------------------
from backend.stt.incremental import Agreement, Fragmenter, stream_end

INCREMENTAL_STEP_S = float(os.environ.get("BP_INCR_STEP_S", "0.7"))      # min new audio between hypotheses
INCREMENTAL_MIN_AUDIO_S = float(os.environ.get("BP_INCR_MIN_AUDIO_S", "1.0"))


class _Frames(list):
    """VAD speech frames plus the stream-clock time (s) at which each frame ended."""
    def __init__(self):
        super().__init__()
        self.t = []

    def add(self, frame, t):
        self.append(frame)
        self.t.append(t)

    def clear(self):
        super().clear()
        self.t.clear()

    def trim(self, k):
        del self[:k]
        del self.t[:k]


class _IncState:
    def __init__(self, source_onset_time=None, session_config=None):
        cfg = session_config or {}
        self.source_onset_time = source_onset_time
        self.agree = Agreement()
        self.frag = Fragmenter(min_words=int(cfg.get("incr_min_words", os.environ.get("BP_INCR_MIN_WORDS", "4"))),
                               max_words=int(cfg.get("incr_max_words", os.environ.get("BP_INCR_MAX_WORDS", "9"))),
                               max_wait_s=float(cfg.get("incr_max_wait_s", os.environ.get("BP_INCR_MAX_WAIT_S", "1.6"))),
                               language=cfg.get("source_lang", "en"),
                               phrase_guard=cfg.get("incr_phrase_guard"))
        self.busy = False
        self.closed = False
        self.last_step = 0.0
        self.committed = 0
        self.context = ""
        self.stream = None   # engine-native streaming state (VoxtralSTT.open_stream), None on Whisper
        self.last_push_t = None   # stream-clock time of the newest audio pushed to the engine (the flush time when no frames are left)


async def _emit_fragment(websocket, session_config, client_info, session_data, text, span, source_onset_time=None, hold_s=None):
    """Translate + voice one agreed fragment; ordered with all other segments by _run_pipeline_task."""
    logging.info(f"INCR emit: hold={hold_s if hold_s is None else round(hold_s, 2)}s words={len(text.split())} span={span} text='{text[:60]}'")   # the fragment policy's share of the lag, greppable
    emitted_at = time.perf_counter()
    trace = {"sent": False, "values": {
        "source_span": span, "stream_origin": session_data.get("source_clock_origin"),
        "emitted_at": emitted_at, "hold_s": hold_s, "text": text}}
    task = asyncio.create_task(_run_pipeline_task(
        websocket, np.zeros(1, dtype=np.float32), time.perf_counter(), True, session_config, client_info,
        pretranscribed=text, source_span=span, source_onset_time=source_onset_time, lag_trace=trace))
    session_data["active_pipeline_task"] = task


def _push_stream_words(inc, words, t):
    if words:
        logging.info(f"INCR stream: +{len(words)} words '{' '.join(words)[:90]}'")
        inc.frag.push([(w, t, t) for w in words], time.perf_counter())
        inc.committed += len(words)


async def _incremental_step(websocket, session_data, session_config, client_info, frames, inc):
    loop = asyncio.get_event_loop()
    try:
        n = len(frames)
        if n == 0 or inc.closed:
            return
        audio = np.concatenate(frames[:n])
        times = list(frames.t[:n])
        stt = session_data.get("stt_model")
        src = session_config.get("source_lang")
        if hasattr(stt, "open_stream"):   # recogniser built for streaming: push new audio only, words are final
            async with session_data["model_call_lock"]:
                if inc.stream is None:
                    inc.stream = await loop.run_in_executor(None, stt.open_stream, None if src == "auto" else src)
                _t = time.perf_counter()
                words = await loop.run_in_executor(None, stt.stream_feed, inc.stream, audio)
                logging.debug(f"INCR stream feed: {n*VAD_FRAME_DURATION/1000:.2f}s audio took {time.perf_counter()-_t:.2f}s")
            frames.trim(n)
            inc.last_push_t = times[-1]
            _push_stream_words(inc, words, times[-1])
            text = inc.frag.pop(time.perf_counter())
            if text:
                await _emit_fragment(websocket, session_config, client_info, session_data, text, inc.frag.span, inc.source_onset_time, inc.frag.hold_s)
            return
        async with session_data["model_call_lock"]:
            if inc.closed:
                return
            segs, _, _ = await loop.run_in_executor(None, lambda: stt.transcribe_audio(
                audio, AUDIO_SAMPLE_RATE, language=None if src == "auto" else src, vad_filter=False,
                initial_prompt=(inc.context[-200:] or None), word_timestamps=True))
        if inc.closed:
            return
        words = [(w.word.strip(), w.start, w.end) for sgm in segs for w in (getattr(sgm, "words", None) or []) if w.word.strip()]
        committed = inc.agree.update(words)
        logging.info(f"INCR step: audio={n*VAD_FRAME_DURATION/1000:.1f}s words={len(words)} committed={len(committed)} pending={len(inc.frag.pending)} hyp='{' '.join(w[0] for w in words)[:90]}'")
        if committed:
            frame_s = VAD_FRAME_DURATION / 1000.0
            def abs_t(rel):   # word time inside the snapshot -> stream clock
                i = min(max(int(rel / frame_s), 0), n - 1)
                return times[i]
            inc.frag.push([(w[0], abs_t(w[1]), abs_t(w[2])) for w in committed], time.perf_counter())
            inc.committed += len(committed)
            inc.context += " " + " ".join(w[0] for w in committed)
            frames.trim(min(n, int(committed[-1][2] / frame_s) + 1))   # audio before the last agreed word is done
        text = inc.frag.pop(time.perf_counter(), next_word=inc.agree.prev[0][0] if inc.agree.prev else None)
        if text:
            await _emit_fragment(websocket, session_config, client_info, session_data, text, inc.frag.span, inc.source_onset_time, inc.frag.hold_s)
    except Exception as e:
        logging.error(f"Backend: Session {client_info}: incremental step error (non-fatal): {e}")
    finally:
        inc.busy = False
        inc.last_step = time.perf_counter()


async def _incremental_close(websocket, session_config, client_info, session_data, frames, inc):
    """Segment ended: voice any agreed-but-unflushed words first; return True if the remainder is too short to transcribe."""
    inc.closed = True
    stt = session_data.get("stt_model")
    if inc.stream is not None or hasattr(stt, "open_stream"):
        for _ in range(300):   # an in-flight push owns the model thread; wait for it, then flush the model's delay window
            if not inc.busy:
                break
            await asyncio.sleep(0.01)
        loop = asyncio.get_event_loop()
        async with session_data["model_call_lock"]:
            if inc.stream is None:
                inc.stream = await loop.run_in_executor(None, stt.open_stream, (None if session_config.get("source_lang") == "auto" else session_config.get("source_lang")))
            tail = np.concatenate(frames) if len(frames) else np.zeros(0, dtype=np.float32)
            words = await loop.run_in_executor(None, lambda: stt.stream_feed(inc.stream, tail, True))
        t_end = stream_end(frames.t, inc.last_push_t)
        frames.clear()
        _push_stream_words(inc, words, t_end)
    text = inc.frag.pop(time.perf_counter(), final=True)
    if text:
        await _emit_fragment(websocket, session_config, client_info, session_data, text, inc.frag.span, inc.source_onset_time, inc.frag.hold_s)
    return inc.stream is not None or (inc.committed > 0 and len(frames) * (VAD_FRAME_DURATION / 1000.0) < 0.3)


async def _feed_captioner_task(websocket, session_data, client_info, audio_chunk):
    captioner = session_data.get("captioner")
    lock = session_data.get("captioner_lock")
    if captioner is None or lock is None or lock.locked():
        return
    async with lock:
        try:
            loop = asyncio.get_event_loop()
            text = await loop.run_in_executor(None, captioner.feed, audio_chunk)
            if text:
                if websocket.client_state != WebSocketState.DISCONNECTED:
                    await websocket.send_text(json.dumps({"type": "caption_partial", "text": text}))
                    _log_session_event(client_info, {"type": "caption_partial", "dir": "out", "text": text})
        except Exception as e:
            logging.error(f"Backend: Session {client_info}: captioner feed error (non-fatal): {e}")

# --- WebSocket Handler ---
async def handle_audio_stream(websocket: WebSocket, token: Optional[str] = None):
    # JWT auth: require a valid bearer token passed as ?token=<jwt> query param.
    # Without this, anyone on the network could open the WebSocket and use the
    # translation pipeline (the pre-hardening state).
    if not token:
        await websocket.close(code=4003, reason="Authentication required: pass ?token=<jwt>")
        return
    try:
        from backend.utils.auth import decode_access_token
        guest_id = decode_access_token(token)
    except Exception:
        await websocket.close(code=4003, reason="Invalid or expired token")
        return
    # Use websocket.scope["client"] to get client host and port.
    # NOTE: app.py's websocket_endpoint (app.py:331) initializes the session under the
    # plain "host:port" key and all active_sessions lookups use client_info as that key,
    # so client_info MUST stay "host:port".
    client_host, client_port = websocket.scope["client"]
    client_info = f"{client_host}:{client_port}"
    logging.info(f"Client connected from {client_info} (guest={guest_id})")
    
    # Initialize timestamps attribute for this WebSocket connection
    websocket.timestamps = {
        "audio_input_start": [], "audio_input_end": [],
        "stt_start": [], "stt_end": [],
        "mt_start": [], "mt_end": [],
        "tts_start": [], "tts_end": [],
        "tts_audio_sent": []
    }

    # Retrieve or initialize session data. client_info is "host:port", matching the key
    # app.py's websocket_endpoint initialized the session under (app.py:331).
    from backend.providers import load_gateway_config as _load_gw_cfg
    _gw_init = _load_gw_cfg()
    _gw_route = _gw_init.get("route") or {}
    _gw_eng = _gw_init.get("engines") or {}
    _gw_vad = _gw_init.get("vad") or {}
    _gw_prov = _gw_init.get("provider") or {}
    session_data = active_sessions.setdefault(client_info, {
        "client_info": client_info,
        "stt_model": None,
        "mt_models": {},
        "tts_engine": None,
        "tts_engine_name": None,
        "vad_instance": None,
        "active_pipeline_task": None,  # T043: tracks the in-flight STT->MT->TTS asyncio.Task for this session, so a new speech-start can cancel a stale one (barge-in, T046)
        "model_call_lock": asyncio.Lock(),  # T046: serializes STT+MT calls on this session's shared model instances; NOT held during TTS, which is the only phase barge-in is allowed to cancel
        "captioner": None,  # T044
        "captioner_lock": asyncio.Lock(),  # T044: bounds captioner.feed() to one in-flight call at a time; a chunk is dropped (not queued) if the previous feed hasn't finished — best-effort, never adds backlog
        "last_transcription_text": None,  # Last non-empty streaming transcription, promoted to final if the tail segment is too short
        "session_config": { # Initialized from gateway config, updated per WebSocket config_update
            "source_lang": _gw_route.get("source_lang", "en"),
            "target_lang": _gw_route.get("target_lang", "sk"),
            "stt_engine": _gw_prov.get("stt_provider") if _gw_prov.get("stt_provider") not in (None, "", "local_modular") else _gw_eng.get("stt_engine", DEFAULT_STT_ENGINE),
            "mt_engine": _gw_prov.get("mt_provider") if _gw_prov.get("mt_provider") not in (None, "", "local_modular") else _gw_eng.get("mt_engine", "opus-mt"),
            "tts_model_choice": _gw_prov.get("tts_provider") if _gw_prov.get("tts_provider") not in (None, "", "local_modular") else _gw_eng.get("tts_engine", DEFAULT_TTS_MODEL),
            "stt_model_size": _gw_eng.get("stt_model", DEFAULT_STT_MODEL_SIZE),
            "speaker_wav_path": None,
            "speaker_text": None,
            "speaker_lang": None,
            "vad_enabled": _gw_vad.get("enabled", True),
            "vad_silence_timeout_s": float(_gw_vad.get("silence_timeout_ms", SILENCE_TIMEOUT * 1000)) / 1000.0,
            "vad_max_segment_s": float(_gw_vad.get("max_segment_ms", MAX_SEGMENT_S * 1000)) / 1000.0,
            "vad_end_of_sentence_gating": True,
            "barge_in": False,  # one-way interpretation: the speaker talking on must not cancel the translation still being voiced
            "language_pack": {},
        }
    })
    session_data["capture_active"] = False
    session_data["capture_generation"] = 0
    session_config = session_data["session_config"] # Reference to the session's config

    audio_queue = deque()
    speech_frames = _Frames() # VAD-detected speech frames of the open utterance (+ stream-clock end time per frame)
    received_samples = 0
    source_clock_origin = None
    utterance_onset_time = None
    inc = None  # _IncState while an utterance is open in incremental mode
    last_speech_time = time.perf_counter()
    in_speech_segment = False
    last_streaming_process_time = time.perf_counter() # Track last time a streaming chunk was processed
    
    # New variables for pre-VAD silence detection
    frame_size_samples = int(AUDIO_SAMPLE_RATE * VAD_FRAME_DURATION / 1000)
    streaming_chunk_samples = int(AUDIO_SAMPLE_RATE * STREAMING_CHUNK_LENGTH)

    # New variables for pre-VAD silence detection
    pre_vad_buffer = deque()
    pre_vad_threshold_met = False

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                # Starlette emits exactly one of these when the peer goes away and raises
                # RuntimeError if receive() is called again after it. This loop only checked
                # for "websocket.receive", so the disconnect message fell through, receive()
                # was called a second time, and the RuntimeError surfaced as two ERROR lines
                # on every client teardown (reproduced 2026-09-28 in the live WS rehearsal).
                # Clients flush with an explicit 'stop', so exiting here keeps the old
                # behaviour: cleanup in the finally block, no extra pipeline work.
                logging.info(f"Client {client_info} disconnected (code {message.get('code')}).")
                break
            if message["type"] == "websocket.receive": # Check for the correct message type
                if "text" in message:
                    data = json.loads(message["text"])
                    if data["type"] == "start":
                        session_data["capture_active"] = True
                        session_data["capture_generation"] += 1
                        logging.info("Received 'start' command. Beginning transcription.")
                        if session_data.get("stt_model") is None:
                            logging.info(f"Backend: Session {client_info}: 'start' received before config_update. Auto-initializing default models...")
                            await initialize_all_models(
                                client_info,
                                session_config["source_lang"], session_config["target_lang"], session_config["tts_model_choice"],
                                stt_model_size=session_config.get("stt_model_size", DEFAULT_STT_MODEL_SIZE),
                                speaker_wav_path=session_config.get("speaker_wav_path"),
                                speaker_text=session_config.get("speaker_text"),
                                speaker_lang=session_config.get("speaker_lang"),
                                vad_enabled_param=session_config.get("vad_enabled", True),
                                websocket=websocket
                            )
                            await websocket.send_text(json.dumps({"type": "models_loading_status", "fully_loaded": True, "route_status": session_data.get("route_status")}))
                        audio_queue.clear()
                        speech_frames.clear()
                        received_samples = 0
                        source_clock_origin = None
                        utterance_onset_time = None
                        pre_vad_buffer.clear() # Clear pre-VAD buffer on start
                        pre_vad_threshold_met = False # Reset threshold flag
                        in_speech_segment = False
                        if inc is not None:
                            inc.closed = True
                            inc = None
                        last_speech_time = time.time()
                        last_streaming_process_time = time.perf_counter()
                    elif data["type"] == "stop":
                        session_data["capture_active"] = False
                        session_data["capture_generation"] += 1
                        tasks = set(session_data.get("pipeline_tasks", set()))
                        if session_data.get("active_pipeline_task"):
                            tasks.add(session_data["active_pipeline_task"])
                        for task in tasks:
                            if not task.done():
                                task.cancel()
                        audio_queue.clear()
                        speech_frames.clear()
                        in_speech_segment = False
                        if inc is not None:
                            inc.closed = True   # an in-flight incremental step must not voice anything after Stop
                            inc = None
                        pre_vad_buffer.clear()
                        pre_vad_threshold_met = False
                        await websocket.send_text(json.dumps({"type": "session_stopped"}))
                    elif data["type"] == "client_event":   # browser playback timing; logged only (BP_LOG_SESSIONS=1)
                        _log_session_event(client_info, {"dir": "in", **{k: v for k, v in data.items() if k in ("type", "event", "t_ms", "duration_s", "queued_s", "rate")}})
                    elif data["type"] == "config_update":
                        # Use session lock to prevent race conditions when
                        # multiple config updates arrive concurrently for the same session
                        session_lock = get_session_lock(client_info)
                        async with session_lock:
                            new_source_lang = data.get("source_lang", session_config["source_lang"])
                            new_target_lang = data.get("target_lang", session_config["target_lang"])
                            new_tts_model_choice = data.get("tts_model_choice", session_config["tts_model_choice"])
                            new_speaker_wav_path = authorize_speaker_wav(data.get("speaker_wav_path", session_config["speaker_wav_path"]))
                            new_speaker_text = data.get("speaker_text", session_config["speaker_text"])
                            new_speaker_lang = data.get("speaker_lang", session_config["speaker_lang"])
                            new_vad_enabled = data.get("vad_enabled", session_config["vad_enabled"]) # Get new VAD enabled state
                            if data.get("strategy") in STRATEGIES:
                                session_config["strategy"] = data["strategy"]
                                _apply_strategy(session_config)
                            elif not session_config.get("strategy"):   # API clients that send none get the configured default, not the raw incremental knobs (they drop words)
                                session_config["strategy"] = default_strategy(new_source_lang, new_target_lang)
                                _apply_strategy(session_config)
                            if isinstance(data.get("incr_phrase_guard"), bool):
                                session_config["incr_phrase_guard"] = data["incr_phrase_guard"]
                            if (isinstance(data.get("xfade_ms"), (int, float))
                                    and (data["xfade_ms"] == 0 or 40 <= data["xfade_ms"] <= 80)):
                                session_config["xfade_ms"] = data["xfade_ms"]
                            if "room_id" in data:   # room mode: this session is the speaker of that room (listeners join /ws/listen)
                                _rid_new = str(data["room_id"])[:64] or None
                                _r_new = _room.get_room(_rid_new, create=False) if _rid_new else None
                                if _rid_new and (_r_new is None or (_r_new.owner is not None and _r_new.owner != guest_id)):
                                    logging.warning(f"Backend: Session {client_info}: room '{_rid_new}' does not exist or belongs to another session; speaker not attached.")
                                    await websocket.send_text(json.dumps({"type": "error", "message": "Room is unavailable to this session"}))
                                    continue
                                if _r_new is not None and _rid_new:
                                    _r_new.src_lang = new_source_lang   # listeners joining later are checked against this language
                                session_config["room_id"] = _rid_new
                            logging.debug(f"Backend: Received config_update: {data}")

                            config_changed = (
                                new_source_lang != session_config["source_lang"] or
                                new_target_lang != session_config["target_lang"] or
                                new_tts_model_choice != session_config["tts_model_choice"] or
                                new_speaker_wav_path != session_config["speaker_wav_path"] or
                                new_speaker_text != session_config["speaker_text"] or
                                new_speaker_lang != session_config["speaker_lang"] or
                                new_vad_enabled != session_config["vad_enabled"]
                            )

                            if config_changed or session_data.get("stt_model") is None:
                                logging.info(f"Backend: Configuration changed. Re-initializing models with: Source={new_source_lang}, Target={new_target_lang}, TTS={new_tts_model_choice}, SpeakerWav={new_speaker_wav_path}, VAD_Enabled={new_vad_enabled}")
                                # Direction must land in session_config BEFORE init: the
                                # piper->piper_sk_personal remap reads target_lang from here,
                                # and with a stale "sk" an EN target keeps the Slovak voice
                                # (measured live 2026-09-29: English read by piper_sk_personal).
                                old_source_lang = session_config["source_lang"]
                                session_config["source_lang"] = new_source_lang
                                session_config["target_lang"] = new_target_lang
                                await initialize_all_models(                                    client_info,
                                    new_source_lang, new_target_lang, new_tts_model_choice,
                                    stt_model_size=data.get("stt_model_size", DEFAULT_STT_MODEL_SIZE if new_source_lang != old_source_lang else session_config["stt_model_size"]),
                                    speaker_wav_path=new_speaker_wav_path, speaker_text=new_speaker_text,
                                    speaker_lang=new_speaker_lang, vad_enabled_param=new_vad_enabled, websocket=websocket
                                )
                                
                                # Check if source language changed and send a translated notification
                                if new_source_lang != old_source_lang:
                                    notification_phrase = f"Input language changed to {new_source_lang}."
                                    translated_notification = notification_phrase
                                    
                                    # Attempt to translate the notification phrase
                                    if new_source_lang != new_target_lang:
                                        # Use session-specific mt_models for notification translation
                                        mt_models_for_notification = session_data.get("mt_models", {})
                                        mt_model_instance = mt_models_for_notification.get(f"en-{new_target_lang}")
                                        if mt_model_instance is None:
                                            # Try to initialize the en-target MT model for this session if not already
                                            try:
                                                await _initialize_mt_model(session_data, "en", new_target_lang, websocket)
                                                mt_model_instance = session_data["mt_models"].get(f"en-{new_target_lang}")
                                            except Exception as e:
                                                logging.warning(f"Backend: Session {client_info}: Could not initialize en-{new_target_lang} MT model for notification: {e}")

                                        if mt_model_instance:
                                            loop = asyncio.get_event_loop()
                                            translated_notification, _ = await loop.run_in_executor(
                                                None,
                                                lambda: mt_model_instance.translate(notification_phrase, "en", new_target_lang)
                                            )
                                            logging.info(f"Backend: Session {client_info}: Translated notification: '{translated_notification}'")
                                        else:
                                            logging.warning(f"Backend: Session {client_info}: MT model for en-{new_target_lang} not available for notification translation.")
                                    
                                    await websocket.send_text(json.dumps({"type": "status", "message": translated_notification}))
                                    await websocket.send_text(json.dumps({"type": "notification", "message": translated_notification, "type": "info"})) # Send as a notification type
                                
                                session_config["source_lang"] = new_source_lang
                                session_config["target_lang"] = new_target_lang
                                # SANDBOX-FIX (2026-09-28): do NOT write back the requested
                                # tts_model_choice here. initialize_all_models may have remapped
                                # it to a measured default (piper->piper_sk_personal) and stored
                                # the effective name; restoring 'piper' orphans the initialized
                                # engine so every later lookup reports "TTS not initialized"
                                # and no synthesis ever runs (seen live over WS).
                                session_config["speaker_wav_path"] = new_speaker_wav_path
                                session_config["speaker_text"] = new_speaker_text
                                session_config["speaker_lang"] = new_speaker_lang
                                session_config["vad_enabled"] = new_vad_enabled # Update session VAD state
                                
                                await websocket.send_text(json.dumps({"type": "status", "message": "Configuration updated and models re-initialized."}))
                                await websocket.send_text(json.dumps({"type": "models_loading_status", "fully_loaded": True, "route_status": session_data.get("route_status")}))
                            else:
                                logging.info(f"Backend: Session {client_info}: Configuration updated, but no model re-initialization needed.")
                                await websocket.send_text(json.dumps({"type": "status", "message": "Configuration updated."}))
                                # the page waits for this ack after any settings change; without it Start hangs for 120 s
                                await websocket.send_text(json.dumps({"type": "models_loading_status", "fully_loaded": True, "route_status": session_data.get("route_status")}))
                elif "bytes" in message:
                    if not session_data.get("capture_active"):
                        continue
                    stt_model_instance = session_data.get("stt_model")
                    vad_instance_session = session_data.get("vad_instance") # Get session-specific VAD instance

                    if stt_model_instance is None:
                        logging.warning(f"Backend: Session {client_info}: STT model not initialized. Skipping audio processing.")
                        continue

                    audio_np = np.frombuffer(message["bytes"], dtype=np.float32)
                    
                    # Sanitize audio_np: replace NaN/Inf with 0
                    if np.isnan(audio_np).any() or np.isinf(audio_np).any():
                        logging.warning("Backend: Detected NaN or Inf in audio_np. Sanitizing to 0.")
                        audio_np = np.nan_to_num(audio_np, nan=0.0, posinf=0.0, neginf=0.0)

                    _log_session_audio(client_info, audio_np)
                    logging.debug(f"Backend: Received {audio_np.size} audio samples from frontend. First 10 samples: {audio_np[:10]}")
                    if audio_np.size > 0:
                        logging.debug(f"Backend: audio_np min: {np.min(audio_np)}, max: {np.max(audio_np)}")
                        logging.debug(f"Backend: audio_np contains NaN: {np.isnan(audio_np).any()}, Inf: {np.isinf(audio_np).any()}")
                    logging.debug(f"Backend: audio_np shape: {audio_np.shape}, dtype: {audio_np.dtype}")
                    # All-zero chunks are digital silence (mic muted / tail gap), NOT speech.
                    # They must still flow into the VAD frame loop below so the
                    # SILENCE_TIMEOUT close branch sees the gap. Skipping them here
                    # with `continue` starves close-eval: trailing silence never
                    # closes (only teardown flushes). WebRTC VAD scores pure zeros
                    # as non-speech, so there is no false-trigger risk.
                    _is_digital_silence = not audio_np.any()
                    if _is_digital_silence:
                        logging.debug("Backend: all-zero audio chunk — feeding as silence for close-eval.")

                    # T044: feed the streaming captioner, fire-and-forget. Never awaited inline —
                    # a slow feed() call must not reintroduce the capture-blocking bug T043 just
                    # fixed. Best-effort: errors are logged and swallowed, they never affect the
                    # real STT/MT/TTS path below, which doesn't read anything this produces.
                    if session_data.get("captioner") is not None:
                        asyncio.create_task(_feed_captioner_task(websocket, session_data, client_info, audio_np.copy()))

                    # Calculate RMS on raw audio (not normalized) to get accurate level readings
                    # Clip to ensure values are within valid range before RMS calculation
                    audio_np_clipped = np.clip(audio_np, -1.0, 1.0)
                    rms = np.sqrt(np.mean(audio_np_clipped**2))
                    
                    # Ensure RMS is a valid number before sending
                    if np.isnan(rms) or np.isinf(rms):
                        logging.warning(f"Backend: Calculated RMS is NaN or Inf ({rms}). Sending 0.0 to frontend.")
                        rms = 0.0
                    
                    await websocket.send_text(json.dumps({"type": "audio_level", "level": float(rms)}))

                    # Anchor the sample clock at packet arrival minus packet duration.
                    # Browser capture/network delay is outside this server-side metric.
                    if source_clock_origin is None:
                        source_clock_origin = time.perf_counter() - len(audio_np) / AUDIO_SAMPLE_RATE
                        session_data["source_clock_origin"] = source_clock_origin
                    received_samples += len(audio_np)
                    pre_vad_threshold_met = _queue_pre_vad_audio(
                        audio_np, audio_queue, pre_vad_buffer, pre_vad_threshold_met)

                    if session_config["vad_enabled"] and pre_vad_threshold_met: # Only run VAD if enabled and threshold met
                        if vad_instance_session is None:
                            logging.warning(f"Backend: Session {client_info}: VAD is enabled but vad_instance is not initialized. Skipping VAD processing.")
                            # Fallback to processing all audio if VAD is not ready
                            if len(audio_queue) >= streaming_chunk_samples:
                                chunk_to_process = np.array(list(audio_queue), dtype=np.float32)
                                # Sanitize chunk_to_process before pipeline
                                if np.isnan(chunk_to_process).any() or np.isinf(chunk_to_process).any():
                                    logging.warning("Backend: Detected NaN or Inf in chunk_to_process (VAD disabled fallback). Sanitizing to 0.")
                                    chunk_to_process = np.nan_to_num(chunk_to_process, nan=0.0, posinf=0.0, neginf=0.0)
                                task = asyncio.create_task(_run_pipeline_task(websocket, chunk_to_process, time.perf_counter(), False, session_config, client_info, source_onset_time=source_clock_origin + (received_samples - len(chunk_to_process)) / AUDIO_SAMPLE_RATE))
                                session_data["active_pipeline_task"] = task
                                audio_queue.clear()
                            continue

                        while len(audio_queue) >= frame_size_samples:
                            frame_float33 = np.array([audio_queue.popleft() for _ in range(frame_size_samples)], dtype=np.float32)
                            
                            # Sanitize frame_float33: replace NaN/Inf with 0
                            if np.isnan(frame_float33).any() or np.isinf(frame_float33).any():
                                logging.warning("Backend: Detected NaN or Inf in VAD frame_float33. Sanitizing to 0.")
                                frame_float33 = np.nan_to_num(frame_float33, nan=0.0, posinf=0.0, neginf=0.0)

                            logging.debug(f"Backend: VAD frame_float33 min: {np.min(frame_float33)}, max: {np.max(frame_float33)}")
                            logging.debug(f"Backend: VAD frame_float33 contains NaN: {np.isnan(frame_float33).any()}, Inf: {np.isinf(frame_float33).any()}")
                            logging.debug(f"Backend: VAD frame_float33 shape: {frame_float33.shape}, dtype: {frame_float33.dtype}")
                            # Add a check for all zeros
                            if not frame_float33.any():
                                logging.debug("Backend: VAD received an all-zero audio frame.")

                            # DO NOT Normalize frame_float33 to [-1.0, 1.0] range individually!
                            # This destroys relative volume information and makes noise look like speech.
                            # Just clip and convert to int16.
                            
                            # Clip to ensure values are within [-1.0, 1.0] before converting to int16
                            frame_float33_clipped = np.clip(frame_float33, -1.0, 1.0)
                            frame_int16 = (frame_float33_clipped * 32767).astype(np.int16) # Use 32767 for max int16 value
                            logging.debug(f"Backend: Session {client_info}: VAD processing frame. AUDIO_SAMPLE_RATE: {AUDIO_SAMPLE_RATE}, frame_int16.dtype: {frame_int16.dtype}")

                            vad_start_time = time.perf_counter()
                            is_speech = vad_instance_session.is_speech(frame_int16.tobytes(), AUDIO_SAMPLE_RATE)
                            vad_end_time = time.perf_counter()
                            logging.debug(f"Backend: Session {client_info}: VAD processing took: {(vad_end_time - vad_start_time)*1000:.2f}ms")
                            
                            frame_rms_float = np.sqrt(np.mean(frame_float33_clipped**2)) # Use clipped frame for RMS
                            # Ensure frame_rms_float is a valid number
                            if np.isnan(frame_rms_float) or np.isinf(frame_rms_float):
                                logging.warning(f"Backend: Calculated frame_rms_float is NaN or Inf ({frame_rms_float}). Treating as 0.0.")
                                frame_rms_float = 0.0

                            logging.debug(f"Backend: Session {client_info}: VAD is_speech: {is_speech}. Frame RMS (float32): {frame_rms_float:.4f}")

                            if is_speech:
                                speech_frames.add(frame_float33, (received_samples - len(audio_queue)) / AUDIO_SAMPLE_RATE)
                                if not in_speech_segment:
                                    logging.info(f"Backend: Speech segment STARTED at {time.perf_counter():.3f}s")
                                    in_speech_segment = True
                                    utterance_onset_time = source_clock_origin + (
                                        received_samples - len(audio_queue) - frame_size_samples) / AUDIO_SAMPLE_RATE
                                    inc = _IncState(utterance_onset_time, session_config) if session_config.get("incremental") else None
                                    # T046 barge-in: only cancel a previous task if it's past STT+MT (lock released) —
                                    # i.e. it's in/about to enter TTS (the only phase where "two voices at once" is a
                                    # real problem) or already finished. If it's still inside STT/MT, let it finish:
                                    # live-tested (test/interrupt_smoke_test.py) confirmed unconditional cancellation
                                    # silently drops most sentences in ordinary back-to-back continuous speech, since
                                    # natural inter-sentence pauses are shorter than one STT+MT round trip.
                                    prev_task = session_data.get("active_pipeline_task")
                                    if (session_config.get("barge_in", False) and prev_task is not None and not prev_task.done()
                                            and not session_data["model_call_lock"].locked()):
                                        logging.info(f"Backend: Session {client_info}: New speech started during TTS/idle — cancelling in-flight pipeline task (barge-in).")
                                        prev_task.cancel()
                                last_speech_time = time.perf_counter()

                                # Safety Valve (vad_max_segment_s bound): force-close long open segments
                                # even without silence — dense speech otherwise waits for teardown.
                                # Next voiced frame opens a chained segment; nothing is dropped.
                                current_speech_duration = len(speech_frames) * (VAD_FRAME_DURATION / 1000.0)
                                max_segment_s = session_config.get("vad_max_segment_s", MAX_SEGMENT_S)
                                if inc is not None:
                                    max_segment_s = max(max_segment_s, 20.0)   # fragments flush as words agree; the valve is a last resort
                                    _stt = session_data.get("stt_model")
                                    if (not inc.busy and time.perf_counter() - inc.last_step >= getattr(_stt, "incr_step_s", INCREMENTAL_STEP_S)
                                            and len(speech_frames) * (VAD_FRAME_DURATION / 1000.0) >= getattr(_stt, "incr_min_audio_s", INCREMENTAL_MIN_AUDIO_S)
                                            and session_data.get("stt_model") is not None):
                                        inc.busy = True
                                        asyncio.create_task(_incremental_step(websocket, session_data, session_config, client_info, speech_frames, inc))
                                if current_speech_duration > max_segment_s:
                                    logging.warning(f"Backend: Speech segment exceeded {max_segment_s:.0f}s ({current_speech_duration:.2f}s). Forcing processing.")
                                    skip_final = inc is not None and await _incremental_close(websocket, session_config, client_info, session_data, speech_frames, inc)
                                    inc = None
                                    if not skip_final and len(speech_frames):
                                        final_speech_segment_np = np.concatenate(speech_frames)
                                        task = asyncio.create_task(_run_pipeline_task(websocket, final_speech_segment_np, last_speech_time, True, session_config, client_info, source_onset_time=utterance_onset_time))
                                        session_data["active_pipeline_task"] = task
                                    speech_frames.clear()
                                    in_speech_segment = False
                                    # Reset buffers
                                    pre_vad_buffer.clear()
                                    pre_vad_threshold_met = False
                                    last_speech_time = 0 # Reset

                                # Streaming chunk processing: process STREAMING_CHUNK_LENGTH (0.5s)
                                # audio chunks during speech so STT starts mid-utterance instead of
                                # waiting for segment close. RMS pre-filter blocks background noise.
                                now = time.perf_counter()
                                if (session_config.get("stream_chunks", STREAM_CHUNKS) and now - last_streaming_process_time >= STREAMING_CHUNK_LENGTH
                                        and len(speech_frames) > 0):
                                    # Collect streaming_chunk_samples worth of audio from speech_frames
                                    needed = streaming_chunk_samples
                                    collected = 0
                                    chunk_parts = []
                                    while collected < needed and speech_frames:
                                        frame = speech_frames[0]
                                        frame_len = len(frame)
                                        if collected + frame_len <= needed:
                                            chunk_parts.append(speech_frames.pop(0))
                                            collected += frame_len
                                        else:
                                            chunk_parts.append(frame[needed - collected:])
                                            speech_frames[0] = frame[:needed - collected]
                                            collected = needed
                                    if chunk_parts and collected > 0:
                                        streaming_segment_np = np.concatenate(chunk_parts)
                                        # RMS pre-filter: skip noise-only chunks (prevents "I'm sorry" loop)
                                        chunk_rms = float(np.sqrt(np.mean(np.clip(streaming_segment_np, -1.0, 1.0) ** 2)))
                                        if chunk_rms >= SILENCE_RMS_THRESHOLD:
                                            chunk_onset = source_clock_origin + (
                                                received_samples - len(audio_queue) - collected) / AUDIO_SAMPLE_RATE
                                            asyncio.create_task(_process_speech_segment_pipeline(
                                                websocket, streaming_segment_np, chunk_onset,
                                                is_final=False, session_config=session_config))
                                        last_streaming_process_time = now

                            elif in_speech_segment:
                                # Silence detected after speech, or speech ended
                                if time.perf_counter() - last_speech_time > session_config.get("vad_silence_timeout_s", SILENCE_TIMEOUT):
                                    skip_final = inc is not None and await _incremental_close(websocket, session_config, client_info, session_data, speech_frames, inc)
                                    inc = None
                                    if speech_frames and not skip_final:
                                        final_dur_s = len(speech_frames) * (VAD_FRAME_DURATION / 1000.0)
                                        # Final segment too short (< 1.0s): Whisper can't transcribe it reliably.
                                        # The last streaming transcription serves as the final result.
                                        if final_dur_s < 1.0:
                                            logging.info(f"Backend: Session {client_info}: Final segment {final_dur_s:.2f}s too short, skipping — last streaming transcription stands as final.")
                                            # Promote last streaming transcription to final so the frontend knows the utterance is done
                                            last_text = session_data.get("last_transcription_text")
                                            if last_text:
                                                await websocket.send_text(json.dumps({"type": "transcription_result", "transcribed": last_text, "is_final": True, "metrics": {"stt_time": 0.0}}))
                                            speech_frames.clear()
                                        else:
                                            final_speech_segment_np = np.concatenate(speech_frames)
                                            # Sanitize final_speech_segment_np before pipeline
                                            if np.isnan(final_speech_segment_np).any() or np.isinf(final_speech_segment_np).any():
                                                logging.warning("Backend: Detected NaN or Inf in final_speech_segment_np. Sanitizing to 0.")
                                                final_speech_segment_np = np.nan_to_num(final_speech_segment_np, nan=0.0, posinf=0.0, neginf=0.0)
                                            logging.info(f"Backend: Final speech segment ENDED at {time.perf_counter():.3f}s. Duration: {final_dur_s:.3f}s")
                                            task = asyncio.create_task(_run_pipeline_task(websocket, final_speech_segment_np, last_speech_time, True, session_config, client_info, source_onset_time=utterance_onset_time))
                                            session_data["active_pipeline_task"] = task
                                            speech_frames.clear()
                                    in_speech_segment = False
                                    # Keep queued source frames for the next segment; reset speech state.
                                    speech_frames.clear() # Redundant but safe
                                    pre_vad_buffer.clear()
                                    pre_vad_threshold_met = False
                            else:
                                # Not in speech segment and current frame is not speech, clear buffers
                                speech_frames.clear() # Redundant but safe
                    elif not session_config["vad_enabled"]: # VAD is disabled, process all incoming audio as one continuous segment
                        if len(audio_queue) >= streaming_chunk_samples:
                            chunk_to_process = np.array(list(audio_queue), dtype=np.float32)
                            # Sanitize chunk_to_process before pipeline
                            if np.isnan(chunk_to_process).any() or np.isinf(chunk_to_process).any():
                                logging.warning("Backend: Detected NaN or Inf in chunk_to_process (VAD disabled). Sanitizing to 0.")
                                chunk_to_process = np.nan_to_num(chunk_to_process, nan=0.0, posinf=0.0, neginf=0.0)
                            task = asyncio.create_task(_run_pipeline_task(websocket, chunk_to_process, time.perf_counter(), False, session_config, client_info, source_onset_time=source_clock_origin + (received_samples - len(chunk_to_process)) / AUDIO_SAMPLE_RATE))
                            session_data["active_pipeline_task"] = task
                            audio_queue.clear()

    except WebSocketDisconnect:
        logging.info(f"Client {client_info} disconnected normally. Final speech_frames size: {len(speech_frames)}")
    except websockets.exceptions.ConnectionClosed as e: # Catch specific websockets connection closed errors
        logging.info(f"Backend: WebSocket connection closed unexpectedly for {client_info}: {e}")
        # No need to send message back, connection is already closed
    except Exception as e:
        logging.error(f"An unexpected error occurred in handle_audio_stream for {client_info}: {e}")
        try:
            await websocket.send_text(json.dumps({"type": "error", "message": f"Backend error: {e}"}))
        except websockets.exceptions.ConnectionClosedOK:
            logging.info(f"Backend: WebSocket connection already closed for {client_info}. Cannot send error message.")
        except Exception as send_error:
            logging.error(f"Backend: Error sending error message to client {client_info}: {send_error}")
    finally:
        logging.info(f"Client {client_info} handler finished. Cleaning up session.")
        
        # Critical cleanup to prevent memory leaks and ensure proper resource management
        # 1. Remove session from active_sessions to prevent unbounded dictionary growth
        # 2. Explicitly delete model references to free GPU/CPU memory
        # 3. Clean up session lock to prevent lock dictionary growth
        
        if client_info in active_sessions:
            _rid_end = (active_sessions[client_info].get("session_config") or {}).get("room_id")
            if _rid_end:
                await _room.end_room(_rid_end)   # the speaker left: listeners are told and the room id is freed
            cleanup_session_models(client_info)
            session_data = active_sessions.pop(client_info)

            # T043: cancel any pipeline task orphaned by an error/disconnect path that didn't
            # already await it, so it doesn't keep running against a torn-down session.
            leftover_task = session_data.get("active_pipeline_task")
            if leftover_task is not None and not leftover_task.done():
                logging.info(f"Backend: Session {client_info}: Cancelling leftover pipeline task during cleanup.")
                leftover_task.cancel()

            # Explicitly delete model references to trigger garbage collection
            if session_data.get("stt_model"):
                logging.debug(f"Backend: Deleting STT model for session {client_info}")
                del session_data["stt_model"]
            
            if session_data.get("tts_engine"):
                logging.debug(f"Backend: Deleting TTS engine ('{session_data.get('tts_engine_name')}') for session {client_info}")
                del session_data["tts_engine"]
            
            # Clean up all MT models
            mt_models = session_data.get("mt_models", {})
            for mt_key in list(mt_models.keys()):
                logging.debug(f"Backend: Deleting MT model {mt_key} for session {client_info}")
                del mt_models[mt_key]
            
            # Clean up VAD instance
            if session_data.get("vad_instance"):
                del session_data["vad_instance"]
            
            logging.info(f"Backend: Session {client_info} removed from active_sessions. Models unloaded.")
        else:
            logging.warning(f"Backend: Session {client_info} not found in active_sessions during cleanup.")
        
        # Clean up session lock
        if client_info in _session_locks:
            del _session_locks[client_info]
            logging.debug(f"Backend: Session lock removed for {client_info}")
        
        # Clean up audio buffers
        audio_queue.clear()
        speech_frames.clear()
        pre_vad_buffer.clear()
        _close_session_audio(client_info)
        _session_stems.pop(client_info, None); _session_chunk_n.pop(client_info, None)
        log_handle = _session_log_files.pop(client_info, None)
        if log_handle and not log_handle.closed:
            log_handle.close()
        
        logging.info(f"Backend: Cleanup complete for client {client_info}.")
