"""Engine registry — one place that answers: which engines exist per stage, what
each one can do, and which ones may ship.

This does NOT rewrite the pipeline. Existing classes and factories stay exactly as
they are; they are described here with a capability manifest and passed through a
licence gate. Selection by config (T010) and gate tests (T009) build on this.

    from backend.registry import engines, select, instantiate, catalog
    cap = instantiate("tts", "piper")            # gate + availability + build
    cap = select("tts", "xtts", allow_noncommercial=True)

Licence policy (owner 2026-11-10): the project is a middleman; users install and configure engines
themselves and are responsible for their own licence compliance. A licence label is a warning, never a block:
  commercial-ok / gpl-3.0   no message
  non-commercial / unknown  `select` logs a warning and still returns the engine
`select` answers "which engine"; `instantiate` additionally requires the engine to be installed here.
Both raise for an engine that is not declared, not implemented or not installed.
"""
from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from typing import Callable, Optional

logger = logging.getLogger(__name__)

STAGES = ("vad", "stt", "mt", "tts", "unified")
LICENSES = ("commercial-ok", "gpl-3.0", "non-commercial", "unknown")
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _ensure_repo_on_path() -> None:
    """Make `import backend...` work regardless of the process CWD."""
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)


@dataclass(frozen=True)
class Capability:
    name: str
    stage: str
    factory: Optional[Callable[[], object]] = None
    probe: Optional[Callable[[], bool]] = None   # cheap availability check, no model load
    languages: Optional[tuple] = None            # None = language comes from the pack, not the engine
    devices: tuple = ("cpu",)
    streaming: bool = False
    license: str = "unknown"
    license_note: str = ""
    resource: str = ""
    notes: str = ""

    def check(self) -> "tuple[bool, Optional[str]]":
        """(installed-here?, reason-if-not). A probe that *errors* is reported as an
        error, never silently folded into 'not installed'."""
        if self.factory is None:
            return False, self.notes or "declared only — no factory yet"
        if self.probe is None:
            return True, None
        try:
            return (True, None) if self.probe() else (False, "not installed here")
        except Exception as exc:  # surface the bug instead of hiding it
            return False, f"probe error: {type(exc).__name__}: {exc}"

    def available(self) -> bool:
        """Installed *and* constructible here. A declared-but-unbuilt engine (factory
        is None) is never 'available'."""
        return self.check()[0]

    def describe(self) -> dict:
        ok, reason = self.check()
        return {
            "name": self.name, "stage": self.stage, "available": ok,
            "unavailable_reason": reason,
            "languages": list(self.languages) if self.languages else None,
            "devices": list(self.devices), "streaming": self.streaming,
            "license": self.license, "license_note": self.license_note,
            "resource": self.resource, "notes": self.notes,
        }


_REGISTRY: dict[tuple[str, str], Capability] = {}


def register(cap: Capability) -> Capability:
    if cap.stage not in STAGES:
        raise ValueError(f"unknown stage '{cap.stage}' (want one of {STAGES})")
    if cap.license not in LICENSES:
        raise ValueError(f"unknown license '{cap.license}' (want one of {LICENSES})")
    key = (cap.stage, cap.name)
    if key in _REGISTRY:
        raise ValueError(f"engine '{cap.name}' already registered for stage '{cap.stage}'")
    _REGISTRY[key] = cap
    return cap


def engines(stage: Optional[str] = None) -> list[Capability]:
    return [c for (s, _), c in sorted(_REGISTRY.items()) if stage is None or s == stage]


def get(stage: str, name: str) -> Capability:
    try:
        return _REGISTRY[(stage, name)]
    except KeyError:
        known = ", ".join(c.name for c in engines(stage)) or "none"
        raise KeyError(f"no engine '{name}' in stage '{stage}' (known: {known})") from None


def license_ok(cap: Capability, allow_noncommercial: bool = False,
               allow_unknown: bool = False) -> bool:
    if cap.license == "commercial-ok":
        return True
    if cap.license == "gpl-3.0":
        return True   # usable locally; distribution must follow GPL-3.0 terms (see select() warning and NOTICE)
    if cap.license == "non-commercial":
        return allow_noncommercial
    return allow_unknown  # unknown: fail closed


def select(stage: str, name: str, allow_noncommercial: bool = False,
           allow_unknown: bool = False) -> Capability:
    """Resolve an engine for use.

    Gateway model: the project orchestrates engines that users install themselves.
    Licence is a warning, not a block — users are responsible for their own engine
    licence compliance. Fail-closed removed.
    """
    cap = get(stage, name)
    if not license_ok(cap, allow_noncommercial, allow_unknown):
        hint = ("confirm the model-card licence before shipping"
                if cap.license == "non-commercial"
                else "confirm the model-card licence")
        logger.warning(
            "registry: engine '%s' (%s) is %s: %s — user is responsible for licence compliance",
            name, stage, cap.license,
            cap.license_note or hint)
    if cap.factory is None:
        raise RuntimeError(f"engine '{name}' ({stage}) is declared but not implemented")
    if not cap.available():
        raise RuntimeError(f"engine '{name}' ({stage}) is registered but not installed here")
    return cap


def instantiate(stage: str, name: str, allow_noncommercial: bool = False,
                allow_unknown: bool = False, **factory_kwargs) -> object:
    """Gate, then check the engine is installed here, then build it.
    Any extra kwargs are passed to the factory callable."""
    cap = select(stage, name, allow_noncommercial, allow_unknown)
    if cap.factory is None:
        raise RuntimeError(f"engine '{name}' ({stage}) is declared but not implemented")
    if not cap.available():
        raise RuntimeError(f"engine '{name}' ({stage}) is registered but not installed here")
    return cap.factory(**factory_kwargs)


def catalog() -> dict:
    return {s: [c.describe() for c in engines(s)] for s in STAGES}


# --------------------------------------------------------------------------
# The real engines, described. Lazy probes so importing this module is cheap
# and torch-free installs still work.

def _has_module(mod: str) -> Callable[[], bool]:
    def probe() -> bool:
        import importlib.util
        _ensure_repo_on_path()
        return importlib.util.find_spec(mod) is not None
    return probe


def _has_file(relpath: str) -> Callable[[], bool]:
    def probe() -> bool:
        return os.path.exists(os.path.join(_REPO_ROOT, relpath))
    return probe


def _has_dir(relpath: str) -> Callable[[], bool]:
    def probe() -> bool:
        return os.path.isdir(os.path.join(_REPO_ROOT, relpath))
    return probe


def _in_tts(key: str) -> Callable[[], bool]:
    """Availability probe for a TTS engine: present in the (guarded) TTS_ENGINES map."""
    def probe() -> bool:
        _ensure_repo_on_path()
        from backend.tts.base import TTS_ENGINES
        return key in TTS_ENGINES
    return probe


def target_tts_engine(engine: str, target: str) -> str:
    """Resolve the automatic Piper choice to the output language, and alias gateway API TTS names."""
    if engine == "fish_speech":
        return "fish_speech_api"
    if engine == "openai_compatible":
        return "openai_tts_api"
    if engine == "openrouter":
        return "openrouter_tts_api"
    if engine != "piper":
        return engine
    voices = {"sk": "piper_generic_sk", "cs": "piper", "en": "piper_generic_en",
              "de": "piper_generic_de", "fr": "piper_generic_fr"}
    if target in voices:
        return voices[target]
    # A voice installed from the catalog (piper_models/pl_PL-gosia-medium.onnx for "pl").
    import glob
    installed = sorted(glob.glob(os.path.join(_REPO_ROOT, "backend", "tts", "piper_models", f"{glob.escape(target)}_*.onnx")))
    if target and installed:
        return _register_piper_voice(os.path.basename(installed[0])[:-len(".onnx")])
    # Safe fallback for any other target — never crash, never silent failure.
    return "piper_generic_en"


def _register_piper_voice(voice: str) -> str:
    """Register one downloaded Piper voice as a TTS engine (once) and return its key."""
    _ensure_repo_on_path()
    from backend.tts.base import TTS_ENGINES, PiperTTS, hardware
    key = f"piper:{voice}"
    if key not in TTS_ENGINES:
        TTS_ENGINES[key] = lambda: PiperTTS(model_id=voice, device=hardware.detect_backend("tts_baseline"))
        register(Capability(key, "tts", factory=_tts_factory(key), probe=_in_tts(key), devices=("cpu",),
                            streaming=True, license="gpl-3.0",
                            license_note="Piper runtime is GPL-3.0-or-later; check the voice's own licence",
                            resource="~60 MB per voice", notes="downloaded from the model catalog"))
    return key


def _tts_factory(key: str) -> Callable[[], object]:
    def make():
        _ensure_repo_on_path()
        from backend.tts.base import TTS_ENGINES
        return TTS_ENGINES[key]()
    return make


def _stt_factory(model_size: str = "base") -> Callable[..., object]:
    def make(**kwargs):
        _ensure_repo_on_path()
        from backend.stt.faster_whisper_stt import FasterWhisperSTT
        size = kwargs.get("model_size", model_size)
        device = kwargs.get("device", "auto")
        compute_type = kwargs.get("compute_type", "int8")
        beam_size = kwargs.get("beam_size", 5)
        return FasterWhisperSTT(model_size=size, device=device, compute_type=compute_type, beam_size=beam_size)
    return make


def _mlx_whisper_factory() -> Callable[..., object]:
    def make(**kwargs):
        _ensure_repo_on_path()
        from backend.stt.mlx_whisper_stt import MLXWhisperSTT
        return MLXWhisperSTT(model_size=kwargs.get("model_size", "large-v3-turbo"), beam_size=kwargs.get("beam_size", 5))
    return make


def _voxtral_factory() -> Callable[..., object]:
    def make(**kwargs):
        _ensure_repo_on_path()
        try:
            import mlx_audio  # noqa: F401   Apple Silicon
        except ImportError:   # NVIDIA GPU through Transformers >= 5.22
            from backend.stt.voxtral_cuda_stt import VoxtralCudaSTT
            return VoxtralCudaSTT()
        from backend.stt.voxtral_stt import VoxtralSTT
        return VoxtralSTT()
    return make


def _nemotron_factory() -> Callable[..., object]:
    def make(**kwargs):
        _ensure_repo_on_path()
        from backend.stt.nemotron_stt import NemotronSTT
        return NemotronSTT()
    return make
def _nemotron_streaming_factory() -> Callable[..., object]:
    def make(**kwargs):
        _ensure_repo_on_path()
        from backend.stt.streaming_stt import make_streaming_stt
        return make_streaming_stt("nemotron_streaming", **kwargs)
    return make


def _whisper_streaming_factory() -> Callable[..., object]:
    def make(**kwargs):
        _ensure_repo_on_path()
        from backend.stt.streaming_stt import make_streaming_stt
        return make_streaming_stt("whisper_streaming", **kwargs)
    return make



def _voxtral_vllm_factory() -> Callable[..., object]:
    def make(**kwargs):
        _ensure_repo_on_path()
        from backend.stt.voxtral_vllm_stt import VoxtralVllmSTT
        return VoxtralVllmSTT()
    return make


def _parakeet_onnx_factory() -> Callable[..., object]:
    def make(**kwargs):
        _ensure_repo_on_path()
        from backend.stt.onnx_parakeet_stt import OnnxParakeetSTT
        return OnnxParakeetSTT()
    return make


def _parakeet_factory(model_name: str = "nvidia/parakeet-tdt-0.6b-v3") -> Callable[..., object]:
    def make(**kwargs):
        _ensure_repo_on_path()
        from backend.stt.parakeet_stt import ParakeetSTT
        name = kwargs.get("model_name", kwargs.get("model_size", model_name))
        device = kwargs.get("device", "cuda")
        compute_type = kwargs.get("compute_type", "float16")
        language = kwargs.get("language", None)
        return ParakeetSTT(model_name=name, device=device, compute_type=compute_type, language=language)
    return make


def _mt_factory(model_path: str = "Helsinki-NLP--opus-mt-en-sk") -> Callable[..., object]:
    def make(**kwargs):
        _ensure_repo_on_path()
        from backend.mt.ctranslate2_mt import CTranslate2MT
        path = kwargs.get("model_path", model_path)
        return CTranslate2MT(model_path=path, device=kwargs.get("device", "cpu"))
    return make


def _nllb_factory() -> Callable[..., object]:
    def make(**kwargs):
        _ensure_repo_on_path()
        from backend.mt.nllb_mt import NLLBMT
        return NLLBMT()
    return make


def _hybrid_mt_factory() -> Callable[..., object]:
    def make(**kwargs):
        _ensure_repo_on_path()
        from backend.mt.hybrid_mt import HybridMT
        return HybridMT()
    return make


def rvc_mlx_factory(**kwargs) -> object:
    _ensure_repo_on_path()
    from backend.tts.rvc_mlx import RVCMLX, RVCConfig
    config = RVCConfig(**kwargs)
    return RVCMLX(config)


def rvc_onnx_factory(**kwargs) -> object:
    _ensure_repo_on_path()
    from backend.tts.rvc_mlx import RVCOnnx, RVCConfig
    config = RVCConfig(**kwargs)
    return RVCOnnx(config)


def _combine(*probes: Callable[[], bool]) -> Callable[[], bool]:
    def probe() -> bool:
        return all(p() for p in probes)
    return probe


def _parakeet_probe() -> Callable[[], bool]:
    """Parakeet needs torch PLUS either nemo or transformers."""
    def probe() -> bool:
        import importlib.util
        try:
            if importlib.util.find_spec("torch") is None:
                return False
        except ModuleNotFoundError:
            return False
        try:
            nemo = importlib.util.find_spec("nemo.collections.asr") is not None
        except ModuleNotFoundError:
            nemo = False
        try:
            tf = importlib.util.find_spec("transformers") is not None
        except ModuleNotFoundError:
            tf = False
        return nemo or tf
    return probe


def _register_defaults() -> None:
    # VAD ------------------------------------------------------------------
    register(Capability(
        "webrtcvad", "vad", factory=lambda: __import__("webrtcvad").Vad(2),
        probe=_has_module("webrtcvad"), devices=("cpu",), streaming=True,
        license="commercial-ok", license_note="webrtcvad is BSD-3-Clause",
        resource="~1 MB",
        notes="default live gate; the live path sets its own aggressiveness "
              "(VAD_AGGRESSIVENESS in backend/main.py); Vad(2) here is the standalone default"))
    register(Capability(
        "silero", "vad", factory=None,
        probe=_combine(_has_module("torch"),
                       _has_file("backend/stt/whisper_streaming_vendor/silero_vad_iterator.py")),
        devices=("cpu",), streaming=True, license="commercial-ok",
        license_note="Silero VAD is MIT (snakers4/silero-vad)",
        resource="~2 MB + torch",
        notes="used through the streaming STT path, not a standalone class "
              "(whisper_streaming_vendor/whisper_online.py loads it via torch.hub)"))

    # STT ------------------------------------------------------------------
    register(Capability(
        "faster_whisper", "stt", factory=_stt_factory("base"),
        probe=_has_module("faster_whisper"), devices=("cpu", "cuda"),
        streaming=False, license="commercial-ok",
        license_note="faster-whisper + CTranslate2 MIT; whisper weights MIT",
        resource="~1 GB per loaded model (int8 smaller)",
        notes="chunked, not streaming; model_size is per-language-pack"))

    register(Capability(
        "mlx_whisper", "stt", factory=_mlx_whisper_factory(),
        probe=_has_module("mlx_whisper"), devices=("cpu",),
        streaming=False, license="commercial-ok",
        license_note="mlx-whisper MIT; whisper weights MIT",
        resource="~1.6 GB (large-v3-turbo) on the Apple GPU; macOS arm64 only",
        notes="Mac default candidate: measured 2026-11-07, see documentation/BENCHMARKS.md; set BP_STT_ENGINE=mlx_whisper"))

    register(Capability(
        "voxtral", "stt", factory=_voxtral_factory(),
        probe=lambda: _has_module("mlx_audio")() or _has_module("transformers")(), devices=("cpu", "cuda"),
        streaming=True, license="commercial-ok",
        license_note="Voxtral Mini 4B Realtime weights Apache 2.0; mlx-audio MIT",
        resource="Apple GPU: ~2.3 GB 4-bit via mlx-audio; NVIDIA: 8.25 GB fp16 via Transformers >= 5.22 (T4 ok); 13 languages, no Slovak",
        notes="streaming recogniser, ~0.5 s behind speech; set BP_STT_ENGINE=voxtral (other sources fall back to mlx_whisper)"))

    register(Capability(
        "nemotron", "stt", factory=_nemotron_factory(),
        probe=_has_module("mlx_audio"), devices=("cpu",),
        streaming=True, license="unknown",
        license_note="NVIDIA Open Model License for the weights (not Apache: read before shipping); mlx-audio MIT",
        resource="~0.64 GB at 8-bit on the Apple GPU; macOS arm64 only; 40 language-locales incl. German, Czech, Slovak",
        notes="UNTESTED on this route (model card + mlx-audio API only, 2026-11-09): set BP_STT_ENGINE=nemotron after the first download; measure with scripts/live/route_check.py"))

    register(Capability(
        "voxtral_vllm", "stt", factory=_voxtral_vllm_factory(),
        probe=_has_module("websockets"), devices=("cuda",),
        streaming=True, license="commercial-ok",
        license_note="Voxtral Mini 4B Realtime weights Apache 2.0; vLLM Apache 2.0",
        resource="separate vLLM server process (own venv), ~15 GB GPU (T4 ok with --max-model-len 3584 --enforce-eager); 13 languages, no Slovak",
        notes="T4 2026-11-09: lag 0.08 s median after the audio, no drift, error 1-3%; set BP_STT_ENGINE=voxtral_vllm and start the server (see backend/stt/voxtral_vllm_stt.py)"))

    register(Capability(
        "parakeet_onnx", "stt", factory=_parakeet_onnx_factory(),
        probe=lambda: _has_module("onnx_asr")() and _has_module("onnxruntime")(), devices=("cpu", "cuda"),
        streaming=True, license="commercial-ok",
        license_note="Parakeet TDT v3 weights CC-BY-4.0 (attribution), onnx-asr MIT",
        resource="~700 MB int8 / 2.5 GB fp32 ONNX; cost scales with audio length (81 ms @0.5 s, 224 ms @3 s on M1 CPU)",
        notes="low-latency streaming engine for BP_INCREMENTAL=1; language auto-detected (see backend/stt/onnx_parakeet_stt.py)"))
    register(Capability(
        "nemotron_streaming", "stt", factory=_nemotron_streaming_factory(),
        probe=_has_module("websockets"), devices=("cuda",),
        streaming=True, license="unknown",
        license_note="NVIDIA Open Model License for the weights (not Apache: read before shipping); SGLang-Omni Apache 2.0",
        resource="separate SGLang-Omni server process, ~8 GB VRAM on T4 (float32); 40 language-locales incl. German, Czech, Slovak",
        notes="Nemotron 3.5 ASR Streaming 0.6B over SGLang-Omni /v1/realtime native WebSocket streaming — no chunk floor, no agreement loop. "
              "Set BP_STT_ENGINE=nemotron_streaming and BP_NEMOTRON_HOST/PORT to reach the server (see backend/stt/streaming_stt.py)"))

    register(Capability(
        "whisper_streaming", "stt", factory=_whisper_streaming_factory(),
        probe=_has_module("faster_whisper"), devices=("cpu", "cuda"),
        streaming=True, license="commercial-ok",
        license_note="faster-whisper + CTranslate2 MIT; whisper weights MIT; vendored ufal whisper_streaming MIT",
        resource="~1 GB per loaded model (int8 smaller)",
        notes="Whisper streaming via OnlineASRProcessor (insert_audio_chunk / process_iter) — Mac / CPU fallback. "
              "Grows the buffer instead of fixed 2 s chunks; set BP_STT_ENGINE=whisper_streaming"))

    # MT -------------------------------------------------------------------
    register(Capability(
        "opus-mt", "mt", factory=_mt_factory(),
        probe=_combine(_has_module("ctranslate2"), _has_dir("ct2_models")),
        devices=("cpu", "cuda"), streaming=False, license="commercial-ok",
        license_note="Helsinki-NLP Opus-MT is per-model (mostly CC-BY-4.0) — verify per pair",
        resource="~300 MB per direction (int8)",
        notes="one model per direction; the default MT; translates a segment at a time. "
              "availability needs BOTH ctranslate2 and converted weights in ct2_models/; "
              "instantiate still fails for a pair that was never converted"))
    register(Capability(
        "nllb", "mt", factory=_nllb_factory(), probe=_has_module("transformers"),
        devices=("cpu", "cuda"), streaming=False, license="non-commercial",
        license_note="NLLB-200 is CC-BY-NC-4.0 (non-commercial)",
        resource="~2.5 GB", notes="200 languages, but not shippable"))
    register(Capability(
        "hybrid-mt", "mt", factory=_hybrid_mt_factory(), probe=_has_module("transformers"),
        devices=("cpu", "cuda"), streaming=False, license="unknown",
        license_note="inherits component licences (verify the components before shipping)",
        resource="varies", notes="backend/mt/hybrid_mt.py"))

    # TTS ------------------------------------------------------------------
    register(Capability(
        "piper", "tts", factory=_tts_factory("piper"), probe=_in_tts("piper"),
        devices=("cpu",), streaming=True, license="gpl-3.0",
        license_note="Piper 1.3 runtime is GPL-3.0-or-later; voice/checkpoint licences require separate review", resource="~60 MB per voice",
        notes="CPU baseline; the voice file under backend/tts/piper_models/ is per-voice "
              "and local-only, so the probe says 'installed' before the voice is guaranteed"))


def _register_optional() -> list:
    """Engines whose module may be absent in a torch-free install. Each entry is
    guarded on its own, so one bad entry cannot silently drop the rest."""
    entries = []
    for name, lang, notes in (("piper_personal", ("en",), "EN fine-tune (local-only voice)"),
                              ("piper_personal_v2", ("en",), "EN fine-tune v2 (local-only)"),
                              ("piper_sk_personal", ("sk",), "SK fine-tune (local-only)"),
                              ("piper_sk_omni", ("sk",), "SK OmniVoice-Piper hybrid voice"),
                              ("piper_generic_sk", ("sk",), "generic SK Piper voice"),
                              ("piper_generic_en", ("en",), "generic EN Piper voice"),
                              ("piper_generic_de", ("de",), "generic DE Piper voice (thorsten-medium)"),
                              ("piper_generic_fr", ("fr",), "generic FR Piper voice (siwis-medium)")):
        entries.append(Capability(
            name, "tts", factory=_tts_factory(name), probe=_in_tts(name),
            languages=lang, devices=("cpu",), streaming=True, license="gpl-3.0",
            license_note="Piper 1.3 runtime is GPL-3.0-or-later; voice/checkpoint licences require separate review", resource="~60 MB per voice",
            notes=notes + " (voice file is local-only; falls back to the generic voice if absent)"))
    entries.append(Capability(
        "hybrid", "tts", factory=_tts_factory("hybrid"), probe=_in_tts("hybrid"),
        devices=("cpu", "cuda", "mps"), streaming=True, license="unknown",
        license_note="inherits component licences (if XTTS is used => non-commercial)",
        resource="varies", notes="backend/tts/hybrid_tts.py (SUPPORTS_STREAMING=True)"))
    entries.append(Capability(
        "omnivoice", "tts", factory=_tts_factory("omnivoice"), probe=_in_tts("omnivoice"),
        devices=("cuda", "mps", "cpu"), streaming=True, license="unknown",
        license_note="confirm the model card licence before shipping",
        resource="~5.8 GB VRAM at 12 steps (T4)",
        notes="cloning; SUPPORTS_STREAMING=True; needs a GPU for real use"))
    entries.append(Capability(
        "xtts", "tts", factory=_tts_factory("xtts"), probe=_in_tts("xtts"),
        devices=("cuda", "mps"), streaming=True, license="non-commercial",
        license_note="Coqui XTTS v2 is under the Coqui Public Model License (non-commercial)",
        resource="~2 GB", notes="cloning; not shippable"))
    # unified (declared, not implemented — FR-014) --------------------------
    entries.append(Capability(
        "qwen3-omni", "unified", factory=None, probe=None, devices=("cuda",),
        streaming=True, license="commercial-ok", license_note="Qwen3-Omni is Apache-2.0",
        resource="~30B params", notes="planned adapter (spec 003 T025); not built yet"))
    # optional GPU engines (declared, not implemented until validated on T4) --
    entries.append(Capability(
        "canary-ast", "stt", factory=None, probe=None, devices=("cuda",),
        streaming=False, license="commercial-ok", license_note="NVIDIA Canary-1B AST is CC-BY-4.0",
        resource="~1-2 GB VRAM", notes="Direct speech→text translation (AST) for SK→EN, collapses STT+MT. Untested on SK — Kaggle T4 validation pending. Declared-only until WER < 0.2 on real mic."))
    entries.append(Capability(
        "parakeet", "stt", factory=_parakeet_factory("nvidia/parakeet-tdt-0.6b-v3"),
        probe=_parakeet_probe(),
        devices=("cuda", "cpu", "mps"),
        streaming=True, license="commercial-ok", license_note="NVIDIA Parakeet TDT 0.6B v3 is CC-BY-4.0",
        resource="~1.2 GB VRAM", notes="Up to 10-13x faster than Whisper on GPU; ~6.3% English WER. 25 European languages incl. SK/CZ."))
    entries.append(Capability(
        "kokoro", "tts", factory=None, probe=None, devices=("cuda", "cpu"),
        streaming=True, license="commercial-ok", license_note="Kokoro 82M is Apache-2.0",
        resource="~1.33 GB VRAM on T4", notes="EN-only TTS, RTF 0.03. Declared-only until ear-graded on T4. No Slovak output."))
    entries.append(Capability(
        "qwen3-tts", "tts", factory=None, probe=None, devices=("cuda",),
        streaming=True, license="commercial-ok", license_note="Qwen3-TTS 0.6B/1.7B is Apache-2.0",
        resource="4-8 GB VRAM", notes="EN zero-shot voice cloning, 3s reference, 97ms first-packet. Declared-only; no Slovak output."))
    entries.append(Capability(
        "chatterbox", "tts", factory=None, probe=None, devices=("cuda",),
        streaming=True, license="commercial-ok", license_note="Chatterbox Multilingual is MIT",
        resource="4-8 GB VRAM", notes="Zero-shot voice cloning, 5-7s reference. MIT licence. Declared-only; no Slovak output."))
    entries.append(Capability(
        "seamless-m4t-v2", "unified", factory=None, probe=None, devices=("cuda",),
        streaming=True, license="non-commercial", license_note="Meta SeamlessM4T v2 is CC-BY-NC 4.0 — non-commercial only",
        resource="~6 GB VRAM", notes="End-to-end S2S; Slovak S2S supported (slk: Sp,Tx,Sp,Tx). Quality reference, not a live path. Fail-closed unless allow_noncommercial=True."))
    # Voice conversion layer (engine-agnostic, MIT) ----------------------------
    entries.append(Capability(
        "rvc-mlx", "tts", factory=rvc_mlx_factory, probe=_has_module("rvc_mlx"),
        devices=("mps", "cpu"), streaming=False, license="commercial-ok",
        license_note="RVC-MLX is MIT (Acelogic/Retrieval-based-Voice-Conversion-MLX)",
        resource="~500 MB model", notes="Engine-agnostic voice layer: train once, any TTS → your voice. Mac only (MLX)."))
    entries.append(Capability(
        "rvc-onnx", "tts", factory=rvc_onnx_factory, probe=_has_module("onnxruntime"),
        devices=("cpu", "cuda"), streaming=False, license="commercial-ok",
        license_note="onyx is MIT (hixady/onyx)", resource="~500 MB model",
        notes="Cross-platform RVC via ONNX Runtime. Linux/Windows/CPU/CUDA. Pack .pth + .index → .onyx first."))
    entries.append(Capability(
        "zonos3", "tts", factory=_tts_factory("zonos3"), probe=_in_tts("zonos3"),
        devices=("mps", "cuda", "cpu"), streaming=True, license="commercial-ok",
        license_note="ZONOS3-Mini weights are Apache-2.0; its runtimes are MIT",
        resource="~4.3 GB peak on M1 Pro (saved-voice mode)",
        notes="Local server via scripts/zonos3_serve.sh; saved-voice cloning, 43 languages; Piper speaks if it is down."))
    entries.append(Capability(
        "fish_speech_api", "tts", factory=_tts_factory("fish_speech_api"), probe=_in_tts("fish_speech_api"),
        devices=("cpu",), streaming=False, license="commercial-ok",
        license_note="Client calls Fish Audio Cloud or self-hosted Fish Speech server",
        resource="network API / sidecar", notes="Zero-shot cloning via FISH_API_KEY or FISH_BASE_URL."))
    entries.append(Capability(
        "openrouter_tts_api", "tts", factory=_tts_factory("openrouter_tts_api"), probe=_in_tts("openrouter_tts_api"),
        devices=("cpu",), streaming=True, license="commercial-ok",
        license_note="Client for OpenRouter /audio/speech (Fish Audio S3 Pro free by default)",
        resource="network API", notes="Stateless cloning from the speaker's clip and chunked PCM streaming via OPENROUTER_API_KEY."))
    entries.append(Capability(
        "openai_tts_api", "tts", factory=_tts_factory("openai_tts_api"), probe=_in_tts("openai_tts_api"),
        devices=("cpu",), streaming=False, license="commercial-ok",
        license_note="OpenAI-compatible /audio/speech API client",
        resource="network API / sidecar", notes="OpenAI or local speech server via OPENAI_API_KEY / OPENAI_BASE_URL."))
    for extra_tts, license_tag, note in (
        ("f5_tts", "commercial-ok", "F5-TTS local cloning wrapper"),
        ("e2_tts", "commercial-ok", "E2-TTS local cloning wrapper"),
        ("fish_audio", "non-commercial", "Local Fish Audio S2-Pro wrapper"),
        ("higgs_audio", "unknown", "Local Higgs Audio wrapper"),
    ):
        entries.append(Capability(
            extra_tts, "tts", factory=_tts_factory(extra_tts), probe=_in_tts(extra_tts),
            devices=("cuda", "mps"), streaming=True, license=license_tag,
            license_note="Verify model weights licence before shipping", resource="GPU",
            notes=note))

    skipped = []
    for cap in entries:
        try:
            register(cap)
        except Exception as exc:  # one bad entry must not drop the others
            logger.warning("registry: skipped %s/%s: %s", cap.stage, cap.name, exc)
            skipped.append((cap.name, str(exc)))
    return skipped


def skipped_optional() -> list:
    """Optional engines that failed to register at import (name, reason). Empty is normal."""
    return list(_OPTIONAL_SKIPPED)


_register_defaults()
_OPTIONAL_SKIPPED = _register_optional()
