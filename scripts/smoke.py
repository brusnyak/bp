#!/usr/bin/env python3
"""Ask a running BP to translate a spoken sentence in both directions. Stdlib only.

    python scripts/smoke.py [--url http://localhost:8000] [en-sk sk-en ...]
"""
import argparse
import json
import sys
import urllib.request


def post(url, body=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=json.dumps(body or {}).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("pairs", nargs="*", default=["en-sk", "sk-en"])
    a = ap.parse_args()
    token = post(f"{a.url}/api/guest")["token"]
    failed = 0
    for pair in a.pairs:
        src, tgt = pair.split("-")
        try:
            r = post(f"{a.url}/api/pipeline/selftest", {"src": src, "tgt": tgt}, token)
            m = r["metrics"]
            print(f"ok   {pair}: {r['transcribed']!r} -> {r['translated']!r}  "
                  f"(stt {m['stt_time']} s, mt {m['mt_time']} s, tts {m['tts_time']} s)")
        except Exception as e:  # report every pair, then fail
            detail = e.read().decode(errors="replace") if hasattr(e, "read") else str(e)
            print(f"FAIL {pair}: {detail}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
