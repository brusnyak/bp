"""Model catalog and hardware-aware gateway planner.

Assembles a unified model + provider list from:
  * curated entries (catalog/curated.json, tracked) — measured, recommended defaults
  * live cache (cache/catalog_live.json, git-ignored) — refreshed from HF/Piper
  * user entries (config/models.user.json, git-ignored) — custom HF/local/provider models
  * gateway providers (backend/providers.py) — NVIDIA NIM, OpenRouter, Gemini, OpenAI/Ollama, Fish Speech, custom

Computes hardware fit, HuggingFace/local installation status, and mode/goal-aware route plans.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CURATED_PATH = os.path.join(REPO_ROOT, "catalog", "curated.json")
LIVE_CACHE_PATH = os.path.join(REPO_ROOT, "cache", "catalog_live.json")
USER_ENTRIES_PATH = os.path.join(REPO_ROOT, "config", "models.user.json")

MODEL_ROOTS = [
    os.path.join(REPO_ROOT, "ct2_models"),
    os.path.join(REPO_ROOT, "onnx_models"),
    os.path.join(REPO_ROOT, "backend", "tts", "piper_models"),
    os.path.join(REPO_ROOT, "models"),
]

_ALL_GATEWAY_LANGS = ["en", "sk", "cs", "de", "fr", "es", "pl", "uk", "ru", "it", "pt", "zh", "ja", "ar", "hi"]


def _load_json(path: str) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _save_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def load_curated() -> list[dict]:
    data = _load_json(CURATED_PATH)
    if isinstance(data, dict) and isinstance(data.get("models"), list):
        return data["models"]
    if isinstance(data, list):
        return data
    return []


def load_live_cache() -> list[dict]:
    data = _load_json(LIVE_CACHE_PATH)
    if isinstance(data, dict) and isinstance(data.get("models"), list):
        return data["models"]
    if isinstance(data, list):
        return data
    return []


def load_user_entries() -> list[dict]:
    data = _load_json(USER_ENTRIES_PATH)
    if isinstance(data, dict) and isinstance(data.get("models"), list):
        return data["models"]
    if isinstance(data, list):
        return data
    return []


def save_user_entry(entry: dict) -> dict:
    existing = [m for m in load_user_entries() if m.get("id") != entry.get("id")]
    existing.append(entry)
    _save_json(USER_ENTRIES_PATH, {"models": existing})
    return entry


@dataclass
class Hardware:
    cpu_cores: int
    ram_gb: float
    gpu_backend: str        # 'cuda' | 'mps' | 'cpu' | 'none'
    gpu_name: Optional[str]
    vram_gb: Optional[float]
    disk_free_gb: float


def _fits(hw: Hardware, m: dict) -> str:
    """'good' | 'ok' | 'too-heavy' from hardware vs min_ram/min_vram/devices."""
    src_kind = (m.get("source") or {}).get("kind")
    if src_kind == "provider":
        return "good" if m.get("installed") else "ok"
    devices = m.get("devices") or ["cpu"]
    backend = hw.gpu_backend
    if backend not in devices and "cpu" not in devices:
        return "too-heavy"
    if hw.ram_gb < (m.get("min_ram_gb") or 0):
        return "too-heavy"
    if backend in ("cuda", "mps") and hw.vram_gb is not None:
        if hw.vram_gb < (m.get("min_vram_gb") or 0):
            return "too-heavy"
    if m.get("min_vram_gb") and hw.vram_gb is None and backend in ("cuda", "mps"):
        return "ok"
    return "good"


def _recommended(models: list[dict]) -> list[dict]:
    """Best local model per (stage, language|pair): fits first, evidence-recommended before untested, measured, then smaller."""
    best: dict[tuple, dict] = {}

    def score(x: dict) -> tuple:
        return (
            1 if (x.get("source") or {}).get("kind") == "provider" else 0,
            x.get("_pref", 1) == 2,
            x.get("fit") != "good",
            x.get("_pref", 1),
            0 if x.get("measured") else 1,
            x.get("size_mb") or 0,
            0 if x.get("recommended") else 1,
        )

    for m in models:
        if m.get("fit") not in ("good", "ok"):
            continue
        key = (m.get("stage"), m.get("pair") or (m.get("languages") or [""])[0])
        cur = best.get(key)
        if cur is None or score(m) < score(cur):
            best[key] = m
    return list(best.values())


def _hf_hub_dir() -> str:
    hf_home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return os.path.join(hf_home, "hub")


def _installed(m: dict) -> bool:
    """Check local model roots, explicit local paths, HuggingFace Hub cache, and provider readiness."""
    source = m.get("source") or {}
    kind = source.get("kind")

    if kind == "provider":
        try:
            from backend.providers import get_provider
            pid = source.get("provider_id") or m.get("engine")
            prov = get_provider(pid) if pid else None
            return bool(prov and prov.get("configured"))
        except Exception:
            return False

    local_path = source.get("local_path") or source.get("path")
    if local_path and os.path.exists(local_path):
        return True

    files = source.get("files") or {}
    for key, finfo in files.items():
        candidates = []
        if isinstance(finfo, dict) and finfo.get("path"):
            candidates.append(finfo["path"])
        if isinstance(key, str) and key:
            candidates.append(key)
            candidates.append(os.path.basename(key))
        for rel in candidates:
            for root in MODEL_ROOTS:
                if os.path.exists(os.path.join(root, rel)):
                    return True

    mid = m.get("id", "")
    repo = source.get("repo") or ""
    for root in MODEL_ROOTS:
        for cand in (mid, mid.replace("/", "--"), mid.replace("/", "-"), repo.replace("/", "--")):
            if cand and (os.path.isdir(os.path.join(root, cand)) or os.path.isfile(os.path.join(root, cand))):
                return True

    # HuggingFace Hub cache (Systran/faster-whisper-base -> models--Systran--faster-whisper-base)
    if repo:
        hub_cache = os.path.join(_hf_hub_dir(), "models--" + repo.replace("/", "--"), "snapshots")
        if os.path.isdir(hub_cache):
            try:
                if any(os.scandir(hub_cache)):
                    return True
            except OSError:
                pass
    return False


def _provider_catalog_entries() -> list[dict]:
    """Expose gateway API/sidecar providers in the model catalog cleanly."""
    try:
        from backend.providers import list_providers
        providers = list_providers()
    except Exception:
        return []
    out: list[dict] = []
    for p in providers:
        if p.get("kind") == "local" or p["id"] == "local_modular":
            continue
        for stage in (p.get("stages") or []):
            if stage not in ("stt", "mt", "tts"):
                continue
            engine_id = p["id"]
            if stage == "tts" and (p.get("kind") == "fish_speech" or p["id"] == "fish_speech"):
                engine_id = "fish_speech_api"
            elif stage == "tts" and p["id"] == "openrouter":
                engine_id = "openrouter_tts_api"
            elif stage == "tts" and p["id"] == "openai_compatible":
                engine_id = "openai_tts_api"
            out.append({
                "id": f"provider-{p['id']}-{stage}",
                "stage": stage,
                "name": f"{p['label']} ({stage.upper()})",
                "engine": engine_id,
                "provider_id": p["id"],
                "languages": list(_ALL_GATEWAY_LANGS),
                "pair": None,
                "size_mb": 0,
                "devices": ["cpu", "cuda", "mps"],
                "min_ram_gb": 0,
                "min_vram_gb": None,
                "streaming": False,
                "clone": bool(stage == "tts" and p.get("clone")),
                "installed": bool(p.get("configured")),
                "fit": "good" if p.get("configured") else "ok",
                "recommended": False,
                "why": p.get("ready_reason") or p.get("notes") or "",
                "notes": f"Provider API ({p.get('base_url') or 'local'}) · model {p.get('default_model')}",
                "source": {
                    "kind": "provider",
                    "provider_id": p["id"],
                    "repo": p.get("default_model") or p["id"],
                    "base_url": p.get("base_url") or "",
                },
            })
    return out


PROFILES = {
    "laptop_cpu": {"label": "Laptop, CPU only", "cpu_cores": 8, "ram_gb": 16.0, "gpu": None},
    "apple_silicon": {"label": "Apple Silicon (M-series)", "cpu_cores": 8, "ram_gb": 16.0,
                      "gpu": {"name": "Apple Silicon MPS", "vram_gb": None, "backend": "mps"}},
    "gpu_8gb": {"label": "GPU server, 8 GB VRAM", "cpu_cores": 8, "ram_gb": 32.0,
                "gpu": {"name": "8 GB CUDA GPU", "vram_gb": 8.0, "backend": "cuda"}},
    "gpu_16gb": {"label": "GPU server, 16 GB VRAM (e.g. T4)", "cpu_cores": 8, "ram_gb": 32.0,
                 "gpu": {"name": "16 GB CUDA GPU", "vram_gb": 16.0, "backend": "cuda"}},
    "gpu_24gb_plus": {"label": "GPU server, 24 GB+ VRAM", "cpu_cores": 16, "ram_gb": 64.0,
                      "gpu": {"name": "24 GB+ CUDA GPU", "vram_gb": 24.0, "backend": "cuda"}},
    "server_cpu": {"label": "Server, CPU only", "cpu_cores": 32, "ram_gb": 64.0, "gpu": None},
}
EVIDENCE_PATH = os.path.join(REPO_ROOT, "catalog", "evidence.json")
_FIT_FROM_EVIDENCE = {"recommended": "good", "ok": "ok", "too-heavy": "too-heavy"}


def hardware_for_profile(key: str, disk_free_gb: float = 0.0) -> Optional[dict]:
    p = PROFILES.get(key)
    if not p:
        return None
    return {"cpu_cores": p["cpu_cores"], "ram_gb": p["ram_gb"], "gpu": p["gpu"], "disk_free_gb": disk_free_gb}


def infer_profile(hardware: dict) -> str:
    gpu = hardware.get("gpu") if isinstance(hardware.get("gpu"), dict) else None
    backend = (gpu or {}).get("backend")
    if backend == "mps":
        return "apple_silicon"
    if backend == "cuda":
        v = (gpu or {}).get("vram_gb") or 0
        return "gpu_24gb_plus" if v >= 20 else ("gpu_16gb" if v >= 12 else "gpu_8gb")
    return "server_cpu" if (hardware.get("cpu_cores") or 0) >= 24 else "laptop_cpu"


def load_evidence() -> dict:
    data = _load_json(EVIDENCE_PATH)
    return data if isinstance(data, dict) else {}


def build_catalog(hardware: dict, stage: Optional[str] = None,
                  lang: Optional[str] = None, q: Optional[str] = None,
                  profile: Optional[str] = None) -> dict:
    """Assemble the full catalog: curated + live cache + user entries + gateway providers."""
    curated = load_curated()
    live = load_live_cache()
    user = load_user_entries()
    providers = _provider_catalog_entries()

    by_id: dict[str, dict] = {}
    for m in curated + live + user + providers:
        mid = m.get("id")
        if not mid:
            continue
        if mid not in by_id or m.get("source", {}).get("kind") == "curated":
            by_id[mid] = m

    models = list(by_id.values())
    hw = Hardware(
        cpu_cores=hardware.get("cpu_cores", 4),
        ram_gb=hardware.get("ram_gb", 8.0),
        gpu_backend=(hardware.get("gpu") or {}).get("backend", "cpu") if isinstance(hardware.get("gpu"), dict) else "cpu",
        gpu_name=(hardware.get("gpu") or {}).get("name") if isinstance(hardware.get("gpu"), dict) else None,
        vram_gb=(hardware.get("gpu") or {}).get("vram_gb") if isinstance(hardware.get("gpu"), dict) else None,
        disk_free_gb=hardware.get("disk_free_gb", 0.0),
    )

    evidence = load_evidence()
    out = []
    for m in models:
        mm = dict(m)
        mm["installed"] = _installed(mm)
        mm["fit"] = _fits(hw, mm)
        mm["fit_basis"] = "api" if (mm.get("source") or {}).get("kind") == "provider" else "spec"
        ev = evidence.get(mm.get("id"))
        if isinstance(ev, dict):
            mm["when"] = ev.get("when") or ""
            mm["avoid_when"] = ev.get("avoid_when") or ""
            mm["measured"] = ev.get("measured") or []
            status = (ev.get("profiles") or {}).get(profile) if profile else None
            if status in _FIT_FROM_EVIDENCE and ev.get("profile_basis") in ("measured", "spec-only"):
                mm["fit"] = _FIT_FROM_EVIDENCE[status]
                mm["fit_basis"] = ev["profile_basis"]
            mm["_pref"] = 0 if status == "recommended" else (2 if status == "untested" else 1)
            if status == "untested":
                mm["fit_basis"] = "untested"
        out.append(mm)

    if stage:
        out = [m for m in out if m.get("stage") == stage]
    if lang:
        out = [m for m in out if lang in (m.get("languages") or [])]
    if q:
        ql = q.lower()
        out = [m for m in out
               if ql in (m.get("name") or "").lower()
               or ql in (m.get("id") or "").lower()
               or ql in (m.get("engine") or "").lower()
               or ql in (m.get("pair") or "").lower()
               or any(ql in (c or "").lower() for c in (m.get("languages") or []))]

    rec_ids = {r["id"] for r in _recommended(out)}
    for m in out:
        m["recommended"] = m["id"] in rec_ids

    langs: dict[str, dict] = {}
    for m in out:
        if (m.get("source") or {}).get("kind") == "provider":
            continue
        for code in (m.get("languages") or []):
            entry = langs.setdefault(code, {"code": code, "name": code.upper(), "stt": 0, "mt_from": 0, "mt_to": 0, "tts": 0})
            st = m.get("stage")
            if st == "stt":
                entry["stt"] += 1
            elif st == "mt":
                pair = m.get("pair") or ""
                if pair.startswith((lang or code) + "-"):
                    entry["mt_from"] += 1
                elif pair.endswith("-" + code):
                    entry["mt_to"] += 1
            elif st == "tts":
                entry["tts"] += 1

    return {
        "hardware": hardware,
        "profile": profile,
        "profiles": [{"key": k, "label": v["label"], "cpu_cores": v["cpu_cores"], "ram_gb": v["ram_gb"], "gpu": v["gpu"]} for k, v in PROFILES.items()],
        "models": out,
        "languages": sorted(langs.values(), key=lambda x: x["code"]),
        "source": {
            "curated": str(os.path.getmtime(CURATED_PATH)) if os.path.exists(CURATED_PATH) else None,
            "refreshed": str(os.path.getmtime(LIVE_CACHE_PATH)) if os.path.exists(LIVE_CACHE_PATH) else None,
        },
    }


def plan_route(
    src: str,
    tgt: str,
    hardware: dict,
    profile: Optional[str] = None,
    goal: str = "near_realtime",
    mode: str = "live",
    voice_clone: Optional[bool] = None,
    preferred_provider: Optional[str] = None,
) -> dict:
    """Best installed-or-installable chain for a language pair, hardware, mode, and goal.

    Preserves the core contract (`src, tgt, stt, mt, tts, missing, total_mb, pivot, note`) while adding
    gateway guidance (`goal, mode, voice_clone, provider, strategy, ready, alternatives`).
    """
    cat = build_catalog(hardware, profile=profile)
    models = cat["models"]
    want_clone = bool(voice_clone) or (goal == "voice_clone")
    want_api = (goal == "api_first") or bool(preferred_provider and preferred_provider != "local_modular")

    def _is_provider(m: dict) -> bool:
        return (m.get("source") or {}).get("kind") == "provider"

    def _sort_key(m: dict, stage: str) -> tuple:
        is_prov = _is_provider(m)
        installed = bool(m.get("installed"))
        fit_rank = {"good": 0, "ok": 1, "too-heavy": 2}.get(m.get("fit"), 1)
        pref_prov_hit = 0 if (preferred_provider and m.get("provider_id") == preferred_provider) else 1

        if stage == "tts" and want_clone:
            clone_rank = 0 if m.get("clone") else 1
            if is_prov:
                prov_rank = 0 if installed else 2
            else:
                prov_rank = 1
            return (clone_rank, fit_rank, pref_prov_hit, prov_rank, 0 if installed else 1, m.get("size_mb") or 0)

        if want_api:
            # Prefer matching / configured provider first, then fast local fallback
            return (pref_prov_hit, 0 if (is_prov and installed) else 1, fit_rank, 0 if installed else 1, 0 if m.get("recommended") else 1, m.get("size_mb") or 0)

        if goal == "accuracy":
            # Prefer high-accuracy local models or configured API MT
            acc_bias = 0 if m.get("recommended") else 1
            return (fit_rank, 1 if is_prov and not installed else 0, acc_bias, -(m.get("size_mb") or 0) if m.get("fit") == "good" else (m.get("size_mb") or 0))

        # Default: near_realtime — local-first, already-installed / streaming / light models first
        return (
            1 if is_prov else 0,
            fit_rank,
            0 if installed else 1,
            0 if m.get("recommended") else 1,
            0 if m.get("streaming") else 1,
            m.get("size_mb") or 0,
        )

    def pick(stage: str, langs_filter: list[str]) -> Optional[dict]:
        cands = [
            m for m in models
            if m.get("stage") == stage
            and m.get("fit") != "too-heavy"
            and any(l in langs_filter for l in (m.get("languages") or []))
        ]
        # Avoid unconfigured API providers unless explicitly requested
        filtered = [m for m in cands if not _is_provider(m) or m.get("installed") or (preferred_provider and m.get("provider_id") == preferred_provider)]
        pool = filtered or cands
        pool.sort(key=lambda m: _sort_key(m, stage))
        return pool[0] if pool else None

    stt = pick("stt", [src])
    tts = pick("tts", [tgt])

    direct_local = [
        m for m in models
        if m.get("stage") == "mt"
        and not _is_provider(m)
        and m.get("pair") == f"{src}-{tgt}"
        and m.get("fit") != "too-heavy"
    ]
    api_mts = [
        m for m in models
        if m.get("stage") == "mt"
        and _is_provider(m)
        and (m.get("installed") or (preferred_provider and m.get("provider_id") == preferred_provider))
    ]

    pivot = False
    if want_api and api_mts:
        api_mts.sort(key=lambda m: _sort_key(m, "mt"))
        mt = api_mts[0]
        note = f"Direct {src}->{tgt} via {mt['name']}."
    elif direct_local:
        direct_local.sort(key=lambda m: _sort_key(m, "mt"))
        mt = direct_local[0]
        note = f"Direct {src}-{tgt} route."
    elif api_mts:
        api_mts.sort(key=lambda m: _sort_key(m, "mt"))
        mt = api_mts[0]
        note = f"No local {src}-{tgt} model; using configured API translator {mt['name']}."
    else:
        mt = pick("mt", [tgt])
        pivot = True
        note = f"No direct {src}-{tgt} MT model; pivoting through English ({src}->en->{tgt})."

    notes = [note]
    if want_clone and tts and not tts.get("clone"):
        notes.append("No cloning TTS fits locally right now — set FISH_API_KEY / FISH_BASE_URL for Fish Speech or run OmniVoice on GPU.")
    if mode == "room":
        notes.append("Room mode shares STT once and runs MT+TTS once per target language.")
    elif mode == "presentation":
        notes.append("Presentation mode broadcasts one speaker to listener devices with pause preservation.")

    chain = {"stt": stt, "mt": mt, "tts": tts}
    missing = [m["id"] for m in chain.values() if m and not m.get("installed") and not _is_provider(m)]
    total_mb = sum((m.get("size_mb") or 0) for m in chain.values() if m and not m.get("installed"))

    strategy = "agree" if mode in ("presentation", "room") else ("phrase" if want_clone else "agree_short")
    chosen_provider = preferred_provider or next(
        (m.get("provider_id") for m in chain.values() if m and _is_provider(m)),
        "local_modular",
    )

    return {
        "src": src,
        "tgt": tgt,
        "stt": stt,
        "mt": mt,
        "tts": tts,
        "missing": missing,
        "total_mb": total_mb,
        "pivot": pivot,
        "note": " ".join(notes),
        "goal": goal,
        "mode": mode,
        "voice_clone": want_clone,
        "provider": chosen_provider,
        "strategy": strategy,
        "ready": not missing and all(m is not None for m in chain.values()),
    }
