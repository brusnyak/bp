"""Spec item 6: "ready" means a sample inference ran. A broken model must never report ready."""
import shutil
import pytest
import backend.main as m

PIPER = {"stage": "tts", "source": {"kind": "piper", "files": {"sk/sk_SK/lili/medium/sk_SK-lili-medium.onnx": {}}}}
MT = {"stage": "mt", "source": {"kind": "hf", "repo": "Helsinki-NLP/opus-mt-en-sk"}}


def test_installed_voice_and_mt_report_ready():
    assert m._sample_inference(PIPER, "x") is True
    assert m._sample_inference(MT, "y") is True


def test_broken_voice_raises(tmp_path, monkeypatch):
    d = tmp_path / "backend" / "tts" / "piper_models"; d.mkdir(parents=True)
    (d / "sk_SK-lili-medium.onnx").write_bytes(b"not a model")
    shutil.copy(m.REPO_ROOT + "/backend/tts/piper_models/sk_SK-lili-medium.onnx.json", d)
    monkeypatch.setattr(m, "REPO_ROOT", str(tmp_path))
    with pytest.raises(Exception):
        m._sample_inference(PIPER, "x")


def test_broken_mt_raises(tmp_path, monkeypatch):
    d = tmp_path / "ct2_models" / "Helsinki-NLP--opus-mt-en-sk"; d.mkdir(parents=True)
    (d / "model.bin").write_bytes(b"junk")
    monkeypatch.setattr(m, "REPO_ROOT", str(tmp_path))
    with pytest.raises(Exception):
        m._sample_inference(MT, "y")


def test_kind_without_check_is_not_ready():
    assert m._sample_inference({"stage": "stt", "source": {"kind": "hf", "repo": "a/b"}}, "z") is None
