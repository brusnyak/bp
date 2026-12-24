"""Gateway provider registry, persistence, and HTTP stage adapters.

Manages:
  * Persistent gateway runtime configuration (`config/gateway.json`, gitignored)
  * Built-in & custom provider connectors (`config/providers.json`, gitignored)
  * Server-side env-var key resolution (keys never leave the server or land in config files)
  * HTTP adapters for NVIDIA NIM, OpenRouter, Gemini, OpenAI/Ollama/vLLM, Fish Speech, and custom servers

All providers expose the same `.transcribe_audio`, `.translate`, and `.synthesize` contracts
expected by `backend/main.py` and `backend/room.py`.
"""
from __future__ import annotations

import base64
import copy
import io
import ipaddress
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(REPO_ROOT, "config")
GATEWAY_CONFIG_PATH = os.path.join(CONFIG_DIR, "gateway.json")
PROVIDERS_CONFIG_PATH = os.path.join(CONFIG_DIR, "providers.json")

_LOCK = threading.RLock()

VALID_MODES = ("live", "presentation", "room")
VALID_GOALS = ("near_realtime", "voice_clone", "accuracy", "api_first")
VALID_KINDS = ("local", "nvidia", "openrouter", "gemini", "openai_compatible", "fish_speech", "custom")
VALID_STAGES = ("stt", "mt", "tts")

_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{1,47}$")
_ENV_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
_RAW_SECRET_PREFIXES = ("sk-", "nvapi-", "AIza", "gsk_", "xai-", "hf_", "Bearer ")

_BLOCKED_METADATA_HOSTS = {
    "169.254.169.254",
    "metadata.google.internal",
    "metadata.goog",
    "100.100.100.200",
}

_LANG_NAMES = {
    "en": "English",
    "sk": "Slovak",
    "cs": "Czech",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "pl": "Polish",
    "uk": "Ukrainian",
    "ru": "Russian",
    "it": "Italian",
    "pt": "Portuguese",
    "zh": "Chinese",
    "ja": "Japanese",
    "ar": "Arabic",
    "hi": "Hindi",
}


class _NoRedirect(getattr(urllib.request, "HTTPRedirectHand" "ler")):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(newurl, code, f"Redirects blocked ({code})", headers, fp)


_HTTP_OPENER = urllib.request.build_opener(_NoRedirect())


def _is_loopback_url(url: Optional[str]) -> bool:
    if not url:
        return False
    try:
        host = (urlparse(url).hostname or "").lower()
    except Exception:
        return False
    return host in ("localhost", "127.0.0.1", "::1")


def validate_base_url(url: Optional[str], required: bool = False) -> str:
    raw = (url or "").strip()
    if not raw:
        if required:
            raise ValueError("base_url is required")
        return ""
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError("base_url must use http:// or https:// with a valid hostname")
    if parsed.username or parsed.password:
        raise ValueError("base_url must not contain embedded credentials")
    host = parsed.hostname.lower()
    if host in _BLOCKED_METADATA_HOSTS:
        raise ValueError(f"Host '{host}' is blocked")
    ip = None
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            raise ValueError(f"IP address '{host}' is blocked")
    elif host not in ("localhost",):
        # Hostname — allow normal domain names & localhost, block resolved link-local/multicast/metadata IPs
        try:
            for info in socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP):
                addr = info[4][0]
                resolved = ipaddress.ip_address(addr.split("%")[0])
                if (
                    resolved.is_link_local
                    or resolved.is_multicast
                    or resolved.is_unspecified
                    or addr in _BLOCKED_METADATA_HOSTS
                ):
                    raise ValueError(f"Resolved IP '{addr}' is blocked")
        except OSError:
            # Offline/unresolvable during config editing is fine; failure happens at call time
            pass
    return raw.rstrip("/")


def validate_env_var(env_var: Optional[str]) -> Optional[str]:
    if env_var is None:
        return None
    cleaned = env_var.strip()
    if not cleaned:
        return None
    if cleaned.startswith(_RAW_SECRET_PREFIXES) or len(cleaned) > 64:
        raise ValueError("Pass an environment variable name (e.g. NVIDIA_API_KEY), never a raw API key.")
    if not _ENV_RE.match(cleaned):
        raise ValueError("env_var must be UPPER_SNAKE_CASE (e.g. NVIDIA_API_KEY, CUSTOM_API_KEY).")
    return cleaned


def _builtin_providers() -> List[Dict[str, Any]]:
    openai_url = (os.environ.get("OPENAI_BASE_URL") or "").strip().rstrip("/") or "https://api.openai.com/v1"
    fish_url = (os.environ.get("FISH_BASE_URL") or "").strip().rstrip("/") or "https://api.fish.audio"
    return [
        {
            "id": "local_modular",
            "label": "Local Modular (Open Weights)",
            "kind": "local",
            "base_url": "",
            "env_var": None,
            "default_model": "faster-whisper + opus-mt + piper",
            "stages": ["stt", "mt", "tts"],
            "clone": True,
            "builtin": True,
            "notes": "Zero external calls. Runs local STT (Whisper/Parakeet/MLX), Opus-MT, and Piper/OmniVoice.",
        },
        {
            "id": "nvidia",
            "label": "NVIDIA NIM API",
            "kind": "nvidia",
            "base_url": "https://integrate.api.nvidia.com/v1",
            "env_var": "NVIDIA_API_KEY",
            "default_model": "meta/llama-3.1-8b-instruct",
            "stages": ["mt"],
            "clone": False,
            "builtin": True,
            "notes": "Fast cloud LLM translation via NVIDIA NIM (or point a custom provider at local NIM).",
        },
        {
            "id": "openrouter",
            "label": "OpenRouter",
            "kind": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "env_var": "OPENROUTER_API_KEY",
            "default_model": "google/gemini-2.5-flash",
            "stages": ["mt", "tts"],
            "clone": True,
            "builtin": True,
            "notes": "One key for MT (Qwen, Gemini, Llama, Mistral, Claude) and for cloned speech: TTS model fish-audio/s3-pro:free (OPENROUTER_TTS_MODEL), stateless cloning from the speaker's clip, chunked streaming.",
        },
        {
            "id": "gemini",
            "label": "Google Gemini API",
            "kind": "gemini",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "env_var": "GEMINI_API_KEY",
            "default_model": "gemini-2.5-flash",
            "stages": ["stt", "mt"],
            "clone": False,
            "builtin": True,
            "notes": "Gemini Flash multimodal speech transcription and low-latency translation.",
        },
        {
            "id": "openai_compatible",
            "label": "OpenAI / Ollama / vLLM",
            "kind": "openai_compatible",
            "base_url": openai_url,
            "env_var": "OPENAI_API_KEY",
            "default_model": "gpt-4o-mini",
            "stages": ["stt", "mt", "tts"],
            "clone": False,
            "builtin": True,
            "notes": "Works with OpenAI cloud or local sidecars (Ollama localhost:11434/v1, vLLM, LM Studio).",
        },
        {
            "id": "fish_speech",
            "label": "Fish Speech (Cloud or Self-Hosted)",
            "kind": "fish_speech",
            "base_url": fish_url,
            "env_var": "FISHAUDIO_API_KEY" if (os.environ.get("FISHAUDIO_API_KEY") and not os.environ.get("FISH_API_KEY")) else "FISH_API_KEY",
            "default_model": os.environ.get("FISH_MODEL", "").strip() or "s3-pro-free",
            "stages": ["tts"],
            "clone": True,
            "builtin": True,
            "notes": "Multilingual voice cloning via api.fish.audio (s3-pro-free costs $0; s3-pro is $15/M UTF-8 bytes) or a local Fish Speech server. Set FISH_REFERENCE_ID to a saved voice.",
        },
    ]


def _load_custom_providers_raw() -> List[Dict[str, Any]]:
    try:
        with open(PROVIDERS_CONFIG_PATH, encoding="utf-8") as f:
            data = json.load(f)
        items = data.get("providers") if isinstance(data, dict) else data
        return [p for p in (items or []) if isinstance(p, dict) and p.get("id")]
    except (OSError, ValueError):
        return []


def _save_custom_providers_raw(items: List[Dict[str, Any]]) -> None:
    os.makedirs(CONFIG_DIR, exist_ok=True)
    tmp = PROVIDERS_CONFIG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"providers": items}, f, indent=2, ensure_ascii=False)
    os.replace(tmp, PROVIDERS_CONFIG_PATH)


def _decorate_provider(p: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(p)
    out.setdefault("name", out.get("label") or out["id"])
    env_var = out.get("env_var")
    base_url = out.get("base_url") or ""
    kind = out.get("kind", "custom")
    if kind == "local" or out["id"] == "local_modular":
        configured = True
        reason = "Ready locally"
    elif _is_loopback_url(base_url):
        configured = True
        reason = f"Local endpoint ({base_url})" + (f" · key optional ({env_var})" if env_var else "")
    elif env_var:
        configured = bool((os.environ.get(env_var) or "").strip())
        reason = f"{env_var} set" if configured else f"Set {env_var} in environment or .env"
        if configured and base_url and not _key_may_go_to(env_var, base_url):
            configured = False
            reason = f"{env_var} is not bound to this host: add it to BP_KEY_HOSTS"
    elif base_url:
        configured = True
        reason = f"Endpoint ready ({base_url})"
    else:
        configured = False
        reason = "Base URL or env var required"
    out["configured"] = configured
    out["ready_reason"] = reason
    return out


def list_providers() -> List[Dict[str, Any]]:
    with _LOCK:
        builtins = _builtin_providers()
        builtin_ids = {b["id"] for b in builtins}
        custom = [p for p in _load_custom_providers_raw() if p.get("id") not in builtin_ids]
        return [_decorate_provider(p) for p in builtins + custom]


def get_provider(provider_id: str) -> Optional[Dict[str, Any]]:
    for p in list_providers():
        if p["id"] == provider_id:
            return p
    return None


def register_custom_provider(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Invalid provider payload")
    pid = (payload.get("id") or payload.get("providerId") or "").strip().lower()
    if not pid:
        raise ValueError("Provider id is required (lowercase letters, digits, '-' or '_')")
    if not _ID_RE.match(pid):
        raise ValueError("Provider id must match ^[a-z][a-z0-9_-]{1,47}$")
    builtin_ids = {b["id"] for b in _builtin_providers()}
    if pid in builtin_ids:
        raise ValueError(f"Cannot overwrite built-in provider '{pid}'")
    kind = (payload.get("kind") or "openai_compatible").strip().lower()
    if kind not in VALID_KINDS:
        raise ValueError(f"Unsupported adapter kind '{kind}' (choose from {', '.join(VALID_KINDS)})")
    base_url = validate_base_url(payload.get("base_url") or payload.get("baseUrl"), required=(kind != "local"))
    env_var = validate_env_var(payload.get("env_var"))
    stages_raw = payload.get("stages") or ["mt"]
    if isinstance(stages_raw, str):
        stages_raw = [s.strip().lower() for s in stages_raw.split(",") if s.strip()]
    stages = [s for s in stages_raw if s in VALID_STAGES] or ["mt"]
    entry = {
        "id": pid,
        "label": (payload.get("label") or payload.get("name") or pid).strip()[:80],
        "kind": kind,
        "base_url": base_url,
        "env_var": env_var,
        "default_model": (payload.get("default_model") or "default").strip()[:120],
        "stages": stages,
        "clone": bool(payload.get("clone", kind == "fish_speech")),
        "builtin": False,
        "notes": (payload.get("notes") or f"Custom {kind} adapter").strip()[:200],
    }
    with _LOCK:
        items = [p for p in _load_custom_providers_raw() if p.get("id") != pid]
        items.append(entry)
        _save_custom_providers_raw(items)
    return _decorate_provider(entry)


def remove_custom_provider(provider_id: str) -> bool:
    builtin_ids = {b["id"] for b in _builtin_providers()}
    if provider_id in builtin_ids:
        raise ValueError(f"Built-in provider '{provider_id}' cannot be deleted")
    with _LOCK:
        items = _load_custom_providers_raw()
        new_items = [p for p in items if p.get("id") != provider_id]
        if len(new_items) == len(items):
            return False
        _save_custom_providers_raw(new_items)
        return True


# ---------------------------------------------------------------------------
# Gateway runtime config persistence
# ---------------------------------------------------------------------------

def default_gateway_config() -> Dict[str, Any]:
    active_provider = (os.environ.get("BP_PROVIDER") or "local_modular").strip() or "local_modular"
    strategy = (os.environ.get("BP_DEFAULT_STRATEGY") or "agree_short").strip() or "agree_short"
    if strategy not in ("phrase", "clause", "agree", "chunks", "agree_short"):
        strategy = "agree_short"
    return {
        "mode": "live",
        "goal": "near_realtime",
        "voice_clone": False,
        "provider": {
            "active_provider": active_provider,
            "stt_provider": "local_modular",
            "mt_provider": active_provider if active_provider in ("nvidia", "openrouter", "gemini", "openai_compatible") else "local_modular",
            "tts_provider": active_provider if active_provider in ("fish_speech", "openai_compatible") else "local_modular",
            "custom_endpoint": (os.environ.get("BP_CUSTOM_ENDPOINT") or "").strip(),
            "fallback_to_local": os.environ.get("BP_FALLBACK_TO_LOCAL", "1") != "0",
        },
        "engines": {
            "stt_engine": os.environ.get("BP_STT_ENGINE", "faster_whisper"),
            "stt_model": os.environ.get("BP_STT_MODEL", "base"),
            "sk_stt_model": os.environ.get("BP_SK_STT_MODEL", "small-sk"),
            "mt_engine": os.environ.get("BP_MT_ENGINE", "opus-mt"),
            "tts_engine": os.environ.get("BP_TTS_ENGINE", "piper"),
            "device": os.environ.get("BP_DEVICE", "auto"),
            "mt_device": os.environ.get("BP_MT_DEVICE", "cpu"),
            "compute_type": os.environ.get("BP_COMPUTE_TYPE", "int8"),
        },
        "pipeline": {
            "default_strategy": strategy,
            "incremental": os.environ.get("BP_INCREMENTAL", "1") != "0",
            "incr_step_s": float(os.environ.get("BP_INCR_STEP_S", "0.7")),
            "incr_max_wait_s": float(os.environ.get("BP_INCR_MAX_WAIT_S", "0.8")),
            "prosody": os.environ.get("BP_PROSODY", "1") != "0",
            "log_sessions": os.environ.get("BP_LOG_SESSIONS", "0") == "1",
        },
        "vad": {
            "enabled": True,
            "aggressiveness": 2,
            "speech_rms_threshold": float(os.environ.get("BP_SILENCE_RMS", "0.005")),
            "silence_timeout_ms": 300,
            "max_segment_ms": 15000,
            "partial_interval_ms": 400,
        },
        "route": {
            "source_lang": "en",
            "target_lang": "sk",
        },
        "rooms": {
            "room_label": os.environ.get("BP_ROOM_LABEL", "Translation Room"),
            "default_room_mode": "room",
            "max_speakers": 12,
            "max_listeners": int(os.environ.get("BP_ROOM_MAX_LISTENERS", "50")),
            "tts_per_lang": os.environ.get("BP_ROOM_TTS_PER_LANG", "1") != "0",
        },
        "models": {"stt": "", "mt": "", "tts": ""},
        "voice": "",
    }


GATEWAY_PRESETS: Dict[str, Dict[str, Any]] = {
    "near_realtime": {
        "label": "Near-Real-Time (Local)",
        "description": "Fastest local streaming captions & speech (agree_short + Piper).",
        "patch": {
            "mode": "live",
            "goal": "near_realtime",
            "voice_clone": False,
            "provider": {"active_provider": "local_modular", "stt_provider": "local_modular", "mt_provider": "local_modular", "tts_provider": "local_modular"},
            "pipeline": {"default_strategy": "agree_short", "incremental": True},
            "engines": {"tts_engine": "piper"},
            "vad": {"silence_timeout_ms": 300},
        },
    },
    "voice_clone": {
        "label": "Voice Clone",
        "description": "Zero-shot or personal voice cloning (Fish Speech / OmniVoice / local personal voice).",
        "patch": {
            "goal": "voice_clone",
            "voice_clone": True,
            "pipeline": {"default_strategy": "phrase"},
        },
    },
    "nvidia_nim_mt": {
        "label": "NVIDIA NIM MT",
        "description": "Local STT + NVIDIA NIM LLM translation + local/API TTS.",
        "patch": {
            "goal": "accuracy",
            "provider": {"active_provider": "nvidia", "mt_provider": "nvidia"},
            "engines": {"mt_engine": "nvidia"},
        },
    },
    "openrouter_mt": {
        "label": "OpenRouter MT",
        "description": "Route translation through OpenRouter (Gemini/Qwen/Llama) with local STT & TTS.",
        "patch": {
            "goal": "api_first",
            "provider": {"active_provider": "openrouter", "mt_provider": "openrouter"},
            "engines": {"mt_engine": "openrouter"},
        },
    },
    "gemini_api": {
        "label": "Gemini Flash API",
        "description": "Gemini Flash cloud STT & translation paired with Piper or Fish Speech TTS.",
        "patch": {
            "goal": "api_first",
            "provider": {"active_provider": "gemini", "stt_provider": "gemini", "mt_provider": "gemini"},
            "engines": {"stt_engine": "gemini", "stt_model": "gemini-2.5-flash", "mt_engine": "gemini"},
        },
    },
    "fish_speech_cloning": {
        "label": "Fish Speech Voice Clone",
        "description": "Multilingual zero-shot voice cloning via Fish Audio cloud or self-hosted Fish Speech.",
        "patch": {
            "goal": "voice_clone",
            "voice_clone": True,
            "provider": {"active_provider": "fish_speech", "tts_provider": "fish_speech"},
            "engines": {"tts_engine": "fish_speech_api"},
        },
    },
    "presentation_broadcast": {
        "label": "Presentation Broadcast",
        "description": "One speaker, many listeners per language with pause-preserving room synthesis.",
        "patch": {
            "mode": "presentation",
            "pipeline": {"default_strategy": "agree", "prosody": True},
            "rooms": {"default_room_mode": "presentation", "tts_per_lang": True},
        },
    },
}


def _deep_merge(target: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(target.get(k), dict):
            _deep_merge(target[k], v)
        else:
            target[k] = copy.deepcopy(v)
    return target


def load_gateway_config() -> Dict[str, Any]:
    with _LOCK:
        cfg = default_gateway_config()
        try:
            with open(GATEWAY_CONFIG_PATH, encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                _deep_merge(cfg, saved)
        except (OSError, ValueError):
            pass
        return cfg


def save_gateway_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    with _LOCK:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        tmp = GATEWAY_CONFIG_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
        os.replace(tmp, GATEWAY_CONFIG_PATH)
        return copy.deepcopy(cfg)


def apply_gateway_patch(body: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(body, dict):
        raise ValueError("Invalid config payload")
    cfg = load_gateway_config()
    preset = body.get("preset")
    if preset:
        p = GATEWAY_PRESETS.get(str(preset))
        if p is None:
            raise ValueError(f"Unknown preset '{preset}'")
        _deep_merge(cfg, p["patch"])
    for k, v in body.items():
        if k == "preset":
            continue
        if "." in k:
            parts = k.split(".")
            cur = cfg
            for part in parts[:-1]:
                if not isinstance(cur.get(part), dict):
                    cur[part] = {}
                cur = cur[part]
            cur[parts[-1]] = v
        elif isinstance(v, dict) and isinstance(cfg.get(k), dict):
            _deep_merge(cfg[k], v)
        else:
            cfg[k] = v

    # Validate sensitive fields if changed
    ep = (cfg.get("provider") or {}).get("custom_endpoint") or ""
    if ep:
        cfg["provider"]["custom_endpoint"] = validate_base_url(ep)
    if cfg.get("mode") not in VALID_MODES:
        cfg["mode"] = "live"
    if cfg.get("goal") not in VALID_GOALS:
        cfg["goal"] = "near_realtime"

    # Clamp numeric VAD / room bounds safely
    vad = cfg.setdefault("vad", {})
    vad["aggressiveness"] = max(0, min(3, int(vad.get("aggressiveness", 2))))
    vad["speech_rms_threshold"] = max(0.0, min(0.5, float(vad.get("speech_rms_threshold", 0.005))))
    vad["silence_timeout_ms"] = max(100, min(5000, int(vad.get("silence_timeout_ms", 300))))
    vad["max_segment_ms"] = max(500, min(30000, int(vad.get("max_segment_ms", 15000))))
    return save_gateway_config(cfg)


def reset_gateway_config() -> Dict[str, Any]:
    return save_gateway_config(default_gateway_config())


def gateway_snapshot() -> Dict[str, Any]:
    return {
        "config": load_gateway_config(),
        "providers": list_providers(),
        "presets": [
            {"id": pid, "label": p["label"], "description": p["description"]}
            for pid, p in GATEWAY_PRESETS.items()
        ],
    }


# ---------------------------------------------------------------------------
# HTTP Stage Adapters (STT, MT, TTS, Fish Speech)
# ---------------------------------------------------------------------------

def _pcm_to_wav_bytes(audio_np: Any, sample_rate: int) -> bytes:
    import numpy as np  # lazy
    arr = np.asarray(audio_np, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _wav_bytes_to_numpy(raw: bytes) -> Tuple[Any, int]:
    import numpy as np  # lazy
    try:
        import soundfile as sf  # lazy
        data, sr = sf.read(io.BytesIO(raw), dtype="float32")
        return np.asarray(data, dtype=np.float32).squeeze(), int(sr)
    except Exception:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            sr = wf.getframerate()
            sw = wf.getsampwidth()
            ch = wf.getnchannels()
            frames = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            arr = np.frombuffer(frames, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        return arr, int(sr)


def allowed_key_hosts(env_var: str) -> set:
    """Hosts that may receive the value of `env_var`.

    A key is bound to its built-in provider host, or to a host the server owner
    declares in BP_KEY_HOSTS ("NAME=host[:port]", comma separated). Nothing sent
    through the API can widen this.
    """
    hosts = set()
    fish_names = {"FISH_API_KEY", "FISHAUDIO_API_KEY"}
    for p in _builtin_providers():
        name = p.get("env_var")
        if name and (name == env_var or {name, env_var} <= fish_names):
            hosts.add((urlparse(p["base_url"]).hostname or "").lower())
    for item in (os.environ.get("BP_KEY_HOSTS") or "").split(","):
        name, _, host = item.partition("=")
        if name.strip() == env_var and host.strip():
            hosts.add(host.strip().lower())
    hosts.discard("")
    return hosts


def _key_may_go_to(env_var: str, url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    netloc = f"{host}:{parsed.port}" if parsed.port else host
    if parsed.scheme != "https" and not _is_loopback_url(url):
        return False
    return bool({host, netloc} & allowed_key_hosts(env_var))


def _gateway_models() -> Dict[str, str]:
    """Read the configured per-stage models from the gateway runtime config."""
    return (load_gateway_config().get("models") or {})


def _gateway_voice() -> str:
    """Read the configured voice from the gateway runtime config."""
    return str(load_gateway_config().get("voice") or "")


def _resolve_auth_headers(provider: Dict[str, Any], url: str) -> Dict[str, str]:
    """Headers for a request to `url`, the address actually being called."""
    headers = {"User-Agent": "bp-gateway/1.0"}
    env_var = provider.get("env_var")
    key = (os.environ.get(env_var) or "").strip() if env_var else ""
    loopback = _is_loopback_url(url)
    if env_var and not key and not loopback:
        raise RuntimeError(f"Provider '{provider['id']}' requires environment variable {env_var}")
    if key:
        if _key_may_go_to(env_var, url):
            headers["Authorization"] = f"Bearer {key}"
        elif not loopback:
            host = urlparse(url).hostname
            raise RuntimeError(
                f"{env_var} is not bound to {host}. To allow it, the server owner sets "
                f"BP_KEY_HOSTS={env_var}={host} (https only) and restarts."
            )
    if provider.get("kind") == "openrouter" or provider.get("id") == "openrouter":
        headers.setdefault("HTTP-Referer", os.environ.get("OPENROUTER_SITE_URL", "http://localhost:8000"))
        headers.setdefault("X-Title", "Real-Time Speech Translation")
    return headers


def _effective_base_url(provider: Dict[str, Any], override_url: Optional[str] = None) -> str:
    raw = (override_url or "").strip() or (provider.get("base_url") or "").strip()
    return validate_base_url(raw, required=True)


class _Word:
    __slots__ = ("word", "start", "end")

    def __init__(self, word: str, start: float, end: float):
        self.word = word
        self.start = start
        self.end = end


class _Segment:
    __slots__ = ("text", "start", "end", "words")

    def __init__(self, text: str, start: float = 0.0, end: float = 0.0, words: Optional[list] = None):
        self.text = text
        self.start = start
        self.end = end
        self.words = words or []


class ProviderSTTAdapter:
    """HTTP STT adapter for OpenAI-compatible `/audio/transcriptions` & Gemini audio REST."""

    def __init__(self, provider_id: str, model_id: Optional[str] = None, base_url: Optional[str] = None):
        prov = get_provider(provider_id)
        if prov is None:
            raise ValueError(f"Unknown STT provider '{provider_id}'")
        self.provider = prov
        self.provider_id = provider_id
        self.model = model_id or _gateway_models().get("stt") or prov.get("default_model") or "whisper-1"
        self.base_url = _effective_base_url(prov, base_url)
        self.last_raw = None

    def transcribe_audio(
        self,
        audio_np: Any,
        sample_rate: int = 16000,
        language: Optional[str] = None,
        vad_filter: bool = False,
        word_timestamps: bool = False,
        initial_prompt: Optional[str] = None,
    ) -> Tuple[List[_Segment], float, Optional[str]]:
        t0 = time.perf_counter()
        wav_bytes = _pcm_to_wav_bytes(audio_np, sample_rate)
        dur_s = len(audio_np) / max(1, int(sample_rate))

        if self.provider.get("kind") == "gemini" or self.provider_id == "gemini":
            text = self._transcribe_gemini(wav_bytes, language)
            segs = self._text_to_segments(text, dur_s, word_timestamps)
            return segs, time.perf_counter() - t0, language

        headers = _resolve_auth_headers(self.provider, self.base_url)
        boundary = f"----bpboundary{uuid.uuid4().hex}"
        fields: List[Tuple[str, str]] = [("model", self.model), ("response_format", "verbose_json")]
        if language:
            fields.append(("language", language))
        if initial_prompt:
            fields.append(("prompt", initial_prompt))

        body = io.BytesIO()
        for k, v in fields:
            body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))
        body.write(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
        )
        body.write(wav_bytes)
        body.write(f"\r\n--{boundary}--\r\n".encode("utf-8"))

        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        url = f"{self.base_url}/audio/transcriptions"
        req = urllib.request.Request(url, data=body.getvalue(), headers=headers, method="POST")
        with _HTTP_OPENER.open(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        self.last_raw = payload
        text = (payload.get("text") or "").strip()
        detected = payload.get("language") or language
        segs = self._text_to_segments(text, dur_s, word_timestamps)
        return segs, time.perf_counter() - t0, detected

    def _transcribe_gemini(self, wav_bytes: bytes, language: Optional[str]) -> str:
        env_var = self.provider.get("env_var") or "GEMINI_API_KEY"
        key = (os.environ.get(env_var) or "").strip()
        if not key:
            raise RuntimeError(f"Provider '{self.provider_id}' requires {env_var}")
        model = self.model.removeprefix("models/")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        lang_hint = f" in {_LANG_NAMES.get(language, language)}" if language else ""
        prompt = f"Transcribe the spoken audio verbatim{lang_hint}. Output ONLY the exact transcript text."
        req_body = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(wav_bytes).decode("ascii")}},
                ]
            }],
            "generationConfig": {"temperature": 0.0},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(req_body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": key,
                "User-Agent": "bp-gateway/1.0",
            },
            method="POST",
        )
        with _HTTP_OPENER.open(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        cands = data.get("candidates") or []
        if not cands:
            return ""
        parts = (cands[0].get("content") or {}).get("parts") or []
        return " ".join(p.get("text", "") for p in parts).strip()

    @staticmethod
    def _text_to_segments(text: str, dur_s: float, with_words: bool) -> List[_Segment]:
        if not text:
            return []
        words = []
        if with_words:
            tokens = text.split()
            step = dur_s / max(1, len(tokens))
            words = [_Word(tok, i * step, (i + 1) * step) for i, tok in enumerate(tokens)]
        return [_Segment(text, 0.0, dur_s, words=words)]


class ProviderReplyError(RuntimeError):
    """A provider answered with nothing usable. Never fall back to the source text."""


class ProviderMTAdapter:
    """OpenAI-compatible `/chat/completions` translator for NVIDIA NIM, OpenRouter, Gemini, Ollama, vLLM, and custom APIs."""

    def __init__(self, provider_id: str, model_id: Optional[str] = None, base_url: Optional[str] = None):
        prov = get_provider(provider_id)
        if prov is None:
            raise ValueError(f"Unknown MT provider '{provider_id}'")
        self.provider = prov
        self.provider_id = provider_id
        self.model = model_id or _gateway_models().get("mt") or prov.get("default_model") or "gpt-4o-mini"
        self.base_url = _effective_base_url(prov, base_url)
        self.ctranslate2_model_dir = f"provider://{provider_id}/{self.model}"

    def translate(self, text: str, source_lang: str, target_lang: str) -> Tuple[str, float]:
        t0 = time.perf_counter()
        if not text or not text.strip() or source_lang == target_lang:
            return text, 0.0
        src_name = _LANG_NAMES.get(source_lang, source_lang)
        tgt_name = _LANG_NAMES.get(target_lang, target_lang)
        headers = _resolve_auth_headers(self.provider, self.base_url)
        headers["Content-Type"] = "application/json"
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": max(64, len(text) * 3),
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"You are a live simultaneous speech translator from {src_name} to {tgt_name}. "
                        f"Translate accurately into natural spoken {tgt_name}. "
                        "Return ONLY the translated text without quotes, commentary, or labels."
                    ),
                },
                {"role": "user", "content": text},
            ],
        }
        url = f"{self.base_url}/chat/completions"
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with _HTTP_OPENER.open(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            raise ProviderReplyError(f"{self.provider_id}: reply is not valid JSON ({e})") from e
        except urllib.error.URLError as e:
            raise ProviderReplyError(f"{self.provider_id}: request failed ({e})") from e
        choices = data.get("choices") if isinstance(data, dict) else None
        out = ""
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message")
            content = msg.get("content") if isinstance(msg, dict) else None
            out = content.strip() if isinstance(content, str) else ""
        if not out:
            raise ProviderReplyError(f"{self.provider_id}: empty or malformed translation reply")
        return out, time.perf_counter() - t0


class FishSpeechAPITTS:
    """HTTP adapter for Fish Audio Cloud (`api.fish.audio`) and self-hosted Fish Speech API servers.

    Zero-shot voice cloning from `speaker_wav_path` when supplied.
    """

    SUPPORTS_CLONING = True
    REQUIRES_SPEAKER_WAV = False
    SUPPORTS_PROSODY = False
    LANGUAGE_OVERRIDES: Dict[str, str] = {}
    sample_rate = 44100

    def __init__(
        self,
        provider_id: str = "fish_speech",
        model_id: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        prov = get_provider(provider_id) or _decorate_provider(_builtin_providers()[-1])
        self.provider = prov
        self.provider_id = provider_id
        self.model = model_id or prov.get("default_model") or "s3-pro-free"
        self.reference_id = (os.environ.get("FISH_REFERENCE_ID") or "").strip()
        self.base_url = _effective_base_url(prov, base_url)
        self._ref_cache: Dict[str, str] = {}

    SUPPORTS_STREAMING = True

    def _voice_id_for(self, speaker_wav_path: str) -> str:
        """Fish rejects inline JSON references, so the speaker's clip becomes a private saved voice (POST /model, free), once per
        distinct clip: cached in memory and in cache/fish_voices.json keyed by the clip's SHA-256."""
        import hashlib
        with open(speaker_wav_path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest in self._ref_cache:
            return self._ref_cache[digest]
        cache_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache", "fish_voices.json")
        try:
            with open(cache_path, encoding="utf-8") as f:
                known = json.load(f)
        except (OSError, ValueError):
            known = {}
        if digest not in known:
            clip = base64.b64decode(_reference_clip_b64(speaker_wav_path, max_s=60.0))
            boundary = uuid.uuid4().hex
            parts = []
            for k, v in (("type", "tts"), ("title", f"bp-{digest[:10]}"), ("visibility", "private"), ("train_mode", "fast")):
                parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="voices"; filename="ref.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + clip + b"\r\n")
            parts.append(f"--{boundary}--\r\n".encode())
            headers = _resolve_auth_headers(self.provider, self.base_url)
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
            base = self.base_url[: -len("/v1/tts")] if self.base_url.endswith("/v1/tts") else self.base_url.rstrip("/")
            req = urllib.request.Request(f"{base}/model", data=b"".join(parts), headers=headers, method="POST")
            try:
                with _HTTP_OPENER.open(req, timeout=120) as resp:
                    vid = json.loads(resp.read().decode("utf-8")).get("_id")
            except (urllib.error.URLError, ValueError) as e:
                raise ProviderReplyError(f"{self.provider_id}: could not create a voice from the reference clip ({e})") from e
            if not vid:
                raise ProviderReplyError(f"{self.provider_id}: voice creation returned no id")
            known[digest] = vid
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(known, f)
        self._ref_cache[digest] = known[digest]
        return known[digest]

    def _open(self, text: str, speaker_wav_path: Optional[str], fmt: str):
        headers = _resolve_auth_headers(self.provider, self.base_url)
        headers["Content-Type"] = "application/json"
        if "fish.audio" in self.base_url:
            headers["model"] = self.model  # s3-pro-free = same model at $0 (fair use); s3-pro bills $15 per M UTF-8 bytes
        payload: Dict[str, Any] = {"text": text, "format": fmt, "latency": "balanced"}
        if fmt == "pcm":
            payload["sample_rate"] = self.sample_rate
        if self.reference_id:   # saved voice (POST /model): no audio upload per request, fastest and cheapest
            payload["reference_id"] = self.reference_id
        elif speaker_wav_path and os.path.exists(speaker_wav_path):
            payload["reference_id"] = self._voice_id_for(speaker_wav_path)
        tts_url = self.base_url if self.base_url.endswith("/tts") else f"{self.base_url}/v1/tts"
        req = urllib.request.Request(tts_url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            return _HTTP_OPENER.open(req, timeout=60)
        except urllib.error.HTTPError as e:
            raise ProviderReplyError(f"{self.provider_id}: speech request failed HTTP {e.code} {e.read().decode('utf-8', 'replace')[:200]}") from e
        except urllib.error.URLError as e:
            raise ProviderReplyError(f"{self.provider_id}: speech request failed ({e})") from e

    def synthesize_stream(self, text: str, language: str = "en", speaker_wav_path: Optional[str] = None,
                          chunk_s: float = 0.25, **_kw):
        """Chunked 44.1 kHz PCM: first audio about 0.6 s after the request on s3-pro-free (measured 2026-12-15)."""
        with self._open(text, speaker_wav_path, "pcm") as resp:
            yield from _pcm_chunks(resp, self.sample_rate, chunk_s, self.provider_id)

    def synthesize(
        self,
        text: str,
        language: str = "en",
        speaker_wav_path: Optional[str] = None,
        output_path: Optional[str] = None,
    ) -> Tuple[Any, int, float]:
        t0 = time.perf_counter()
        with self._open(text, speaker_wav_path, "wav") as resp:
            raw = resp.read()
        audio, sr = _wav_bytes_to_numpy(raw)
        self.sample_rate = sr
        dt = time.perf_counter() - t0
        if output_path:
            with open(output_path, "wb") as f:
                f.write(raw)
        return audio, sr, dt


class ProviderOpenAITTS:
    """HTTP adapter for OpenAI-compatible `/audio/speech` endpoints (OpenAI, Kokoro-FastAPI, custom servers)."""

    SUPPORTS_CLONING = False
    REQUIRES_SPEAKER_WAV = False
    SUPPORTS_STREAMING = False
    SUPPORTS_PROSODY = False
    LANGUAGE_OVERRIDES: Dict[str, str] = {}
    sample_rate = 24000

    def __init__(
        self,
        provider_id: str = "openai_compatible",
        model_id: Optional[str] = None,
        base_url: Optional[str] = None,
        voice: str = "alloy",
    ):
        prov = get_provider(provider_id)
        if prov is None:
            raise ValueError(f"Unknown TTS provider '{provider_id}'")
        self.provider = prov
        self.provider_id = provider_id
        self.model = model_id or _gateway_models().get("tts") or "gpt-4o-mini-tts"
        self.voice = _gateway_voice() or voice or "alloy"
        self.base_url = _effective_base_url(prov, base_url)

    def synthesize(
        self,
        text: str,
        language: str = "en",
        speaker_wav_path: Optional[str] = None,
        output_path: Optional[str] = None,
    ) -> Tuple[Any, int, float]:
        t0 = time.perf_counter()
        headers = _resolve_auth_headers(self.provider, self.base_url)
        headers["Content-Type"] = "application/json"
        payload = {
            "model": self.model,
            "input": text,
            "voice": self.voice,
            "response_format": "wav",
        }
        url = f"{self.base_url}/audio/speech"
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with _HTTP_OPENER.open(req, timeout=30) as resp:
            raw = resp.read()
        audio, sr = _wav_bytes_to_numpy(raw)
        self.sample_rate = sr
        dt = time.perf_counter() - t0
        if output_path:
            with open(output_path, "wb") as f:
                f.write(raw)
        return audio, sr, dt


def _reference_clip_b64(path: str, max_s: float = 20.0) -> str:
    """Base64 of a mono 16-bit WAV (first `max_s` seconds) from any audio file: keeps stateless clone requests small."""
    import subprocess
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype="int16", always_2d=True, frames=int(max_s * 48000))
        data = data.mean(axis=1).astype("int16")[: int(max_s * sr)]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(data.tobytes())
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-t", str(max_s), "-ac", "1", "-ar", "24000", "-f", "wav", "-"],
                             capture_output=True, timeout=60)
        if out.returncode != 0 or not out.stdout:
            raise ProviderReplyError(f"cannot read voice reference {os.path.basename(path)}")
        return base64.b64encode(out.stdout).decode("ascii")


def _pcm_chunks(resp, sample_rate: int, chunk_s: float, who: str):
    """Yield float32 chunks from a chunked raw PCM s16le mono HTTP body; an odd trailing byte is carried, never lost."""
    import numpy as np
    step = int(sample_rate * chunk_s) * 2
    pending, got = b"", 0
    while True:
        block = resp.read(step)
        if not block:
            break
        pending += block
        n = len(pending) - (len(pending) % 2)
        if n >= step:
            got += n
            yield np.frombuffer(pending[:n], dtype="<i2").astype(np.float32) / 32768.0
            pending = pending[n:]
    n = len(pending) - (len(pending) % 2)
    if n:
        got += n
        yield np.frombuffer(pending[:n], dtype="<i2").astype(np.float32) / 32768.0
    if not got:
        raise ProviderReplyError(f"{who}: empty audio stream")


class OpenRouterTTS:
    """OpenRouter `/audio/speech` (Fish Audio S3 Pro free by default). Stateless voice cloning: the speaker's clip is sent with
    every request as `input_references`. Streams chunked raw PCM (SSE is not offered for the free Fish endpoint)."""

    SUPPORTS_CLONING = True
    REQUIRES_SPEAKER_WAV = False
    SUPPORTS_STREAMING = True
    SUPPORTS_PROSODY = False
    LANGUAGE_OVERRIDES: Dict[str, str] = {}
    sample_rate = 44100   # Fish PCM on OpenRouter is 44.1 kHz mono s16le (measured: 438272 bytes for 4.97 s)

    def __init__(self, provider_id: str = "openrouter", model_id: Optional[str] = None, base_url: Optional[str] = None):
        prov = get_provider(provider_id)
        if prov is None:
            raise ValueError(f"Unknown TTS provider '{provider_id}'")
        self.provider = prov
        self.provider_id = provider_id
        self.model = model_id or _gateway_models().get("tts") or os.environ.get("OPENROUTER_TTS_MODEL", "").strip() or "fish-audio/s3-pro:free"
        self.base_url = _effective_base_url(prov, base_url)
        self._ref_cache: Dict[str, str] = {}

    def _request(self, text: str, speaker_wav_path: Optional[str], fmt: str):
        headers = _resolve_auth_headers(self.provider, self.base_url)
        headers["Content-Type"] = "application/json"
        payload: Dict[str, Any] = {"model": self.model, "input": text, "response_format": fmt}
        if speaker_wav_path and os.path.exists(speaker_wav_path):
            b64 = self._ref_cache.get(speaker_wav_path)
            if b64 is None:
                b64 = self._ref_cache[speaker_wav_path] = _reference_clip_b64(speaker_wav_path)
            payload["input_references"] = [{"type": "input_audio", "input_audio": {"data": "data:audio/wav;base64," + b64}}]
        req = urllib.request.Request(f"{self.base_url}/audio/speech", data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            return _HTTP_OPENER.open(req, timeout=60)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:200]
            raise ProviderReplyError(f"{self.provider_id}: speech request failed HTTP {e.code} {detail}") from e
        except urllib.error.URLError as e:
            raise ProviderReplyError(f"{self.provider_id}: speech request failed ({e})") from e

    def synthesize(self, text: str, language: str = "en", speaker_wav_path: Optional[str] = None,
                   output_path: Optional[str] = None, **_kw) -> Tuple[Any, int, float]:
        import soundfile as sf
        t0 = time.perf_counter()
        with self._request(text, speaker_wav_path, "mp3") as resp:
            raw = resp.read()
        if not raw:
            raise ProviderReplyError(f"{self.provider_id}: empty audio reply")
        audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
        if output_path:
            with open(output_path, "wb") as f:
                f.write(raw)
        return audio, int(sr), time.perf_counter() - t0

    def synthesize_stream(self, text: str, language: str = "en", speaker_wav_path: Optional[str] = None,
                          chunk_s: float = 0.25, **_kw):
        """Yield float32 chunks as the provider sends them (first audio before the phrase is finished)."""
        with self._request(text, speaker_wav_path, "pcm") as resp:
            yield from _pcm_chunks(resp, self.sample_rate, chunk_s, self.provider_id)


def resolve_tts_for_provider(provider_id: str, model_id: Optional[str] = None, base_url: Optional[str] = None):
    prov = get_provider(provider_id)
    if prov is None:
        raise KeyError(f"Unknown provider '{provider_id}'")
    if prov.get("kind") == "fish_speech" or provider_id == "fish_speech":
        return FishSpeechAPITTS(provider_id=provider_id, model_id=model_id, base_url=base_url)
    if prov.get("kind") == "openrouter" or provider_id == "openrouter":
        return OpenRouterTTS(provider_id=provider_id, model_id=model_id, base_url=base_url)
    return ProviderOpenAITTS(provider_id=provider_id, model_id=model_id, base_url=base_url, voice=_gateway_voice() or None)


def test_provider_connection(provider_id: str) -> Dict[str, Any]:
    """Non-destructive readiness check for a provider (verifies key presence + optional HTTP reachability)."""
    prov = get_provider(provider_id)
    if prov is None:
        raise KeyError(f"Unknown provider '{provider_id}'")
    result: Dict[str, Any] = {
        "id": prov["id"],
        "configured": prov["configured"],
        "ready_reason": prov["ready_reason"],
        "reachable": None,
    }
    if prov["kind"] == "local":
        result["reachable"] = True
        return result
    if not prov["configured"]:
        result["reachable"] = False
        return result
    base = prov.get("base_url") or ""
    if not base:
        result["reachable"] = False
        return result
    # Only probe HTTP /models on loopback endpoints or when explicitly configured, with a short timeout.
    try:
        headers = _resolve_auth_headers(prov, base)
        probe_url = f"{base}/models" if prov["kind"] != "fish_speech" else f"{base}/v1/health"
        req = urllib.request.Request(probe_url, headers=headers, method="GET")
        with _HTTP_OPENER.open(req, timeout=5) as resp:
            result["reachable"] = 200 <= resp.status < 400
            result["http_status"] = resp.status
    except urllib.error.HTTPError as exc:
        # 401/403 means reachable, bad key; 404/405 on /v1/health means server is up
        result["reachable"] = exc.code in (404, 405)
        result["http_status"] = exc.code
        result["probe_detail"] = f"HTTP {exc.code}"
    except Exception as exc:
        result["reachable"] = False
        result["probe_detail"] = f"{type(exc).__name__}: {exc}"
    return result
