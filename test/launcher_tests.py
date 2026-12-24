"""scripts/bp_cli.py: the `bp` command. Stdlib only, so it runs before .venv exists."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bp_cli  # noqa: E402


def test_detect_profile():
    assert bp_cli.detect_profile("Darwin", "arm64", False) == "mac"
    assert bp_cli.detect_profile("Darwin", "x86_64", False) == "cpu"
    assert bp_cli.detect_profile("Linux", "x86_64", True) == "nvidia"
    assert bp_cli.detect_profile("Windows", "AMD64", True) == "nvidia"
    assert bp_cli.detect_profile("Linux", "aarch64", False) == "cpu"


def test_preset_env_reads_real_presets():
    env = bp_cli.preset_env(ROOT, "cpu")
    assert env["BP_STT_MODEL"] == "small" and env["BP_DEFAULT_STRATEGY"] == "phrase"
    assert not [k for k in env if k.startswith("#")]


def test_launch_env_lets_the_user_override_the_preset():
    env = bp_cli.launch_env(ROOT, "cpu", {"BP_STT_MODEL": "base", "PATH": "x"})
    assert env["BP_STT_MODEL"] == "base" and env["BP_DEFAULT_STRATEGY"] == "phrase" and env["PATH"] == "x"


def test_status_and_stop_when_nothing_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bp_cli, "ROOT", tmp_path)
    monkeypatch.setenv("BP_PORT", "8799")
    assert bp_cli.main(["status"]) == 1
    assert bp_cli.main(["stop"]) == 0
    assert "not running" in capsys.readouterr().out.lower()


def test_stale_pid_file_is_removed_not_killed(tmp_path, monkeypatch):
    monkeypatch.setattr(bp_cli, "ROOT", tmp_path)
    monkeypatch.setenv("BP_PORT", "8799")
    pid_file = tmp_path / "logs" / "bp.pid"
    pid_file.parent.mkdir()
    pid_file.write_text(str(os.getpid()))          # a live process that is not our server
    assert bp_cli.main(["stop"]) == 0
    assert not pid_file.exists()


def test_start_without_setup_says_what_to_do(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bp_cli, "ROOT", tmp_path)
    monkeypatch.setenv("BP_PORT", "8799")
    assert bp_cli.main(["start", "--no-open"]) == 2
    assert "bp setup" in capsys.readouterr().out


def test_bare_bp_means_start(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bp_cli, "ROOT", tmp_path)
    monkeypatch.setenv("BP_PORT", "8799")
    assert bp_cli.main([]) == 2
    assert "bp setup" in capsys.readouterr().out


def test_setup_installs_the_detected_profile(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(bp_cli, "ROOT", tmp_path)
    monkeypatch.setattr(bp_cli, "_detect_profile", lambda: "cpu")
    monkeypatch.setattr(bp_cli.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or type("R", (), {"returncode": 0})())
    assert bp_cli.main(["setup"]) == 0
    assert calls[0][calls[0].index("--profile") + 1] == "cpu"
    assert (tmp_path / ".bp-profile").read_text() == "cpu"
