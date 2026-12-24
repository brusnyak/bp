"""The model and voice the operator configured must reach every provider request."""
import pytest
from backend import providers


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-value")
    base = providers.default_gateway_config()
    base["models"] = {"stt": "vendor/ears", "mt": "vendor/brain", "tts": "vendor/mouth"}
    base["voice"] = "voice-7"
    monkeypatch.setattr(providers, "load_gateway_config", lambda: base)


def test_configured_models_are_used(configured):
    assert providers.ProviderSTTAdapter("openrouter").model == "vendor/ears"
    assert providers.ProviderMTAdapter("openrouter").model == "vendor/brain"
    assert providers.resolve_tts_for_provider("openrouter").model == "vendor/mouth"


def test_explicit_model_wins_over_configuration(configured):
    assert providers.ProviderMTAdapter("openrouter", model_id="other").model == "other"


def test_configured_voice_reaches_openai_compatible_tts(configured):
    assert providers.ProviderOpenAITTS("openrouter").voice == "voice-7"


def test_defaults_are_unchanged_without_configuration(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-value")
    base = providers.default_gateway_config()
    assert base.get("models", {}) == {} or not any(base["models"].values())
    monkeypatch.setattr(providers, "load_gateway_config", lambda: base)
    assert providers.ProviderOpenAITTS("openrouter").voice == "alloy"


def test_config_patch_keeps_models_and_voice(monkeypatch):
    saved = {}
    monkeypatch.setattr(providers, "load_gateway_config", providers.default_gateway_config)
    monkeypatch.setattr(providers, "save_gateway_config", lambda cfg: saved.update(cfg) or cfg)
    providers.apply_gateway_patch({"models": {"mt": "vendor/brain"}, "voice": "voice-7"})
    assert saved["models"]["mt"] == "vendor/brain" and saved["voice"] == "voice-7"
