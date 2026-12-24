#!/usr/bin/env python3
"""bp — the `bp` command. Stdlib only, so it runs before .venv exists.

Installed to $BP_BIN/bp by install.sh / install.ps1. Commands:

    bp                      # same as `bp start`
    bp start [--no-open] [--foreground]
    bp stop
    bp status
    bp setup [--profile mac|nvidia|cpu] [--langs de,sk,cs]
    bp update
    bp logs
"""
import argparse
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LANGS = "de,sk,cs"


def detect_profile(system, machine, has_nvidia):
    """Pick a hardware profile. Pure and testable (monkeypatched)."""
    if has_nvidia:
        return "nvidia"
    if system == "Darwin" and machine == "arm64":
        return "mac"
    return "cpu"


def _has_nvidia():
    return shutil.which("nvidia-smi") is not None


# Paths are resolved from ROOT at call time, so tests can point the command at an empty directory.
def _pid_file():
    return ROOT / "logs" / "bp.pid"


def _log_file():
    return ROOT / "logs" / "bp.log"


def _profile_file():
    return ROOT / ".bp-profile"


def _detect_profile():
    return detect_profile(platform.system(), platform.machine(), _has_nvidia())


def _load_profile():
    if _profile_file().exists():
        return _profile_file().read_text().strip() or _detect_profile()
    return _detect_profile()


def preset_env(root, profile):
    """Read root/presets/<profile>.env -> dict (KEY=VALUE; skip blank and # lines)."""
    env_file = Path(root) / "presets" / f"{profile}.env"
    env = {}
    if not env_file.exists():
        return env
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip()
    return env


def launch_env(root, profile, base_env):
    """Preset values, then base_env on top (the user wins)."""
    env = dict(preset_env(root, profile))
    env.update(base_env)
    return env


def _port():
    return int(os.environ.get("BP_PORT", "8000"))


def _url():
    return "http://localhost:%d" % _port()


def is_running():
    """True if this server answers on its port."""
    try:
        with urllib.request.urlopen(_url() + "/ui/manifest.webmanifest", timeout=1) as r:
            return r.status == 200 and "Speech" in r.read().decode("utf-8", "replace")
    except OSError:
        return False


def _tail(path, n):
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return lines[-n:]


def _print_tail(path, n):
    for line in _tail(path, n):
        print(line)


def _venv_python():
    if os.name == "nt":
        return ROOT / ".venv" / "Scripts" / "python.exe"
    return ROOT / ".venv" / "bin" / "python"


def cmd_status(args):
    if is_running():
        print("running at %s" % _url())
        return 0
    print("not running")
    return 1


def cmd_stop(args):
    running = is_running()
    pid_file = _pid_file()
    if pid_file.exists():
        if running:  # a silent port means a stale file: never kill that pid
            try:
                os.kill(int(pid_file.read_text().strip()), signal.SIGTERM)
            except (ValueError, ProcessLookupError):
                pass
            for _ in range(50):
                if not is_running():
                    break
                time.sleep(0.2)
        pid_file.unlink()
    elif running:
        print("running, but not started by bp; stop it where you started it")
        return 1
    print("stopped" if running else "not running")
    return 0


def _start_background(args, env):
    _log_file().parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(_log_file(), "ab", buffering=0)
    # Detach so the server survives the terminal that started it.
    detach = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
              if os.name == "nt" else {"start_new_session": True})
    proc = subprocess.Popen(
        [str(_venv_python()), "app.py"],
        cwd=str(ROOT),
        env=env,
        stdout=log_fh,
        stderr=log_fh,
        stdin=subprocess.DEVNULL,
        **detach,
    )
    try:
        _pid_file().write_text(str(proc.pid))
    finally:
        log_fh.close()

    deadline = time.time() + 90
    while time.time() < deadline:
        if proc.poll() is not None:
            print("server exited; last log lines:")
            _print_tail(_log_file(), 20)
            return 1
        if is_running():
            print(_url())
            if not args.no_open:
                webbrowser.open(_url())
            return 0
        time.sleep(0.5)

    print("timed out waiting for server; last log lines:")
    _print_tail(_log_file(), 20)
    return 1


def cmd_start(args):
    if is_running():
        print(_url())
        if not args.no_open:
            webbrowser.open(_url())
        return 0

    venv_py = _venv_python()
    if not venv_py.exists():
        print("Not set up yet. Run: bp setup")
        return 2

    env = launch_env(ROOT, _load_profile(), os.environ.copy())

    if args.foreground:
        proc = subprocess.run(
            [str(venv_py), "app.py"], cwd=str(ROOT), env=env
        )
        return proc.returncode

    return _start_background(args, env)


def _run_setup(profile, langs):
    cmd = [sys.executable, "scripts/setup.py"]
    if profile:
        cmd += ["--profile", profile]
    if langs:
        cmd += ["--langs", langs]
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def cmd_setup(args):
    profile = args.profile or _load_profile()
    rc = _run_setup(profile, args.langs)
    if rc == 0:
        _profile_file().write_text(profile)
    return rc


def cmd_update(args):
    cmd_stop(args)
    subprocess.run(["git", "-C", str(ROOT), "pull", "--ff-only"], check=True)
    return _run_setup(_load_profile(), None)


def cmd_logs(args):
    _print_tail(_log_file(), 50)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bp")
    sub = parser.add_subparsers(dest="cmd")

    p_start = sub.add_parser("start", help="start the server (default command)")
    p_start.add_argument("--no-open", action="store_true")
    p_start.add_argument("--foreground", action="store_true")

    sub.add_parser("stop", help="stop the server")
    sub.add_parser("status", help="show whether the server is running")

    p_setup = sub.add_parser("setup", help="install the project (.venv, models, ...)")
    p_setup.add_argument("--profile", choices=["mac", "nvidia", "cpu"])
    p_setup.add_argument("--langs", default=DEFAULT_LANGS)

    sub.add_parser("update", help="stop, pull, then re-setup with the saved profile")
    sub.add_parser("logs", help="print the last 50 log lines")

    argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(argv or ["start"])
    cmd = args.cmd
    if cmd == "start":
        return cmd_start(args)
    if cmd == "stop":
        return cmd_stop(args)
    if cmd == "status":
        return cmd_status(args)
    if cmd == "setup":
        return cmd_setup(args)
    if cmd == "update":
        return cmd_update(args)
    if cmd == "logs":
        return cmd_logs(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
