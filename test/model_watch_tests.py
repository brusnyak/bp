"""Watch public model lists for new speech models. No network and no keys in tests."""
from scripts.model_watch import collect, diff, render

OPENROUTER = {"data": [
    {"id": "v/ears", "architecture": {"input_modalities": ["audio"], "output_modalities": ["transcription"]},
     "pricing": {"prompt": "0.00001", "completion": "0"}},
    {"id": "v/mouth:free", "architecture": {"input_modalities": ["text"], "output_modalities": ["speech"]},
     "pricing": {"prompt": "0", "completion": "0"}},
    {"id": "v/relay", "architecture": {"input_modalities": ["audio"], "output_modalities": ["speech"]},
     "pricing": {"prompt": "0.1", "completion": "0"}},
    {"id": "v/chat", "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]}, "pricing": {}},
]}


def fake_fetch(url):
    if "openrouter.ai" in url:
        return OPENROUTER
    assert url.startswith("https://huggingface.co/api/models?")
    if "pipeline_tag=automatic-speech-recognition" in url and "language=sk" in url:
        return [{"id": "org/sk-asr", "tags": ["sk", "license:apache-2.0"]}]
    return []


def test_collect_classifies_speech_models_only():
    found = {(e["source"], e["id"]): e for e in collect(fake_fetch)}
    assert found[("openrouter", "v/ears")]["stage"] == "stt"
    assert found[("openrouter", "v/mouth:free")]["stage"] == "tts"
    assert found[("openrouter", "v/mouth:free")]["free"] is True
    assert found[("openrouter", "v/relay")]["stage"] == "sts"
    assert ("openrouter", "v/chat") not in found
    hf = found[("huggingface", "org/sk-asr")]
    assert hf["stage"] == "stt" and "sk" in hf["languages"] and hf["url"] == "https://huggingface.co/org/sk-asr"


def test_diff_reports_only_new_entries():
    old = collect(fake_fetch)
    new = old + [{"source": "openrouter", "id": "v/new", "stage": "tts", "languages": [], "free": False, "url": "u"}]
    assert [e["id"] for e in diff(old, new)] == ["v/new"]
    assert diff(new, new) == []


def test_render_lists_each_entry_with_stage_and_link():
    text = render([{"source": "huggingface", "id": "org/x", "stage": "stt", "languages": ["sk"], "free": None,
                    "url": "https://huggingface.co/org/x"}])
    assert "org/x" in text and "stt" in text and "https://huggingface.co/org/x" in text


def test_one_failing_source_does_not_hide_the_others():
    def flaky(url):
        if "huggingface" in url:
            raise OSError("down")
        return OPENROUTER
    assert any(e["source"] == "openrouter" for e in collect(flaky))
