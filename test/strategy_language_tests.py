"""Start speaking mid-sentence wherever the languages allow it; German waits for the whole phrase."""
import pytest
from backend import main as bm


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    monkeypatch.delenv("BP_DEFAULT_STRATEGY", raising=False)
    monkeypatch.setattr(bm, "load_gateway_config", lambda: {"pipeline": {"default_strategy": "agree_short"}})


@pytest.mark.parametrize("src,tgt", [("en", "sk"), ("sk", "en"), ("cs", "en"), ("en", "cs"), (None, None)])
def test_streaming_languages_start_mid_sentence(src, tgt):
    assert bm.default_strategy(src, tgt) == "agree_short"


@pytest.mark.parametrize("src,tgt", [("de", "en"), ("en", "de"), ("DE-de", "sk")])
def test_german_waits_for_the_whole_phrase(src, tgt):
    assert bm.default_strategy(src, tgt) == "phrase"


def test_owner_environment_setting_still_wins(monkeypatch):
    monkeypatch.setenv("BP_DEFAULT_STRATEGY", "agree_short")
    assert bm.default_strategy("de", "en") == "agree_short"
