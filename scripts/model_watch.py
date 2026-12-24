#!/usr/bin/env python3
"""Watch public model lists for new speech models.

Standard library only, no API keys.

collect(fetch)   -> list of {"source","id","stage","languages","free","url"}
diff(old, new)   -> entries of new whose (source, id) is not in old
render(entries)  -> markdown
main()           -> --state / --report; snapshots + report of new entries
"""

import argparse
import json
import sys
from pathlib import Path
from urllib.request import urlopen

OPENROUTER_URL = "https://openrouter.ai/api/v1/models?output_modalities=all"

# pipeline_tag -> stage
HF_TAGS = (
    ("automatic-speech-recognition", "stt"),
    ("translation", "mt"),
    ("text-to-speech", "tts"),
    ("audio-to-audio", "sts"),
)
HF_LANGUAGES = ("sk", "cs", "en")
# newest catches releases; trending catches a notable model after newer uploads bury it
HF_SORTS = ("createdAt", "trendingScore")
HF_URL = (
    "https://huggingface.co/api/models"
    "?pipeline_tag={tag}&filter={lang}&sort={sort}&direction=-1&limit=30"
)

DEFAULT_STATE_DIR = Path("cache/model_watch")
DEFAULT_STATE = DEFAULT_STATE_DIR / "state.json"
DEFAULT_REPORT = DEFAULT_STATE_DIR / "report.md"


def _zero(value):
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _is_free(pricing):
    if not pricing:
        return False
    return all(_zero(v) for v in pricing.values())


def _openrouter_entry(model):
    arch = model.get("architecture") or {}
    input_modalities = arch.get("input_modalities") or []
    output_modalities = arch.get("output_modalities") or []
    if "transcription" in output_modalities:
        stage = "stt"
    elif "speech" in output_modalities:
        stage = "sts" if "audio" in input_modalities else "tts"
    else:
        return None
    return {
        "source": "openrouter",
        "id": model.get("id"),
        "stage": stage,
        "languages": [],
        "free": _is_free(model.get("pricing") or {}),
        "url": "https://openrouter.ai/models/{}".format(model.get("id")),
    }


def _hf_entry(model, tag, stage, lang):
    mid = model.get("id")
    if not mid:
        return None
    return {
        "source": "huggingface",
        "id": mid,
        "stage": stage,
        "languages": [lang],
        "free": True,
        "url": "https://huggingface.co/{}".format(mid),
    }


def _collect_openrouter(fetch, errors):
    try:
        data = fetch(OPENROUTER_URL)
    except Exception as error:
        errors.append("openrouter: {}".format(error))
        return []
    return [e for e in (_openrouter_entry(m) for m in data.get("data", []) or []) if e]


def _collect_hf(fetch, errors):
    entries = []
    for tag, stage in HF_TAGS:
        for lang in HF_LANGUAGES:
            for sort in HF_SORTS:
                try:
                    models = fetch(HF_URL.format(tag=tag, lang=lang, sort=sort))
                except Exception as error:
                    errors.append("huggingface {}/{}/{}: {}".format(tag, lang, sort, error))
                    continue
                entries.extend(e for e in (_hf_entry(m, tag, stage, lang) for m in models or []) if e)
    return entries


def _merge(entries):
    merged = {}
    order = []
    for entry in entries:
        key = (entry["source"], entry["id"])
        if key not in merged:
            merged[key] = {
                "source": entry["source"],
                "id": entry["id"],
                "stage": entry["stage"],
                "languages": list(entry["languages"]),
                "free": entry["free"],
                "url": entry["url"],
            }
            order.append(key)
        else:
            previous = merged[key]["languages"]
            seen = set(previous)
            for lang in entry["languages"]:
                if lang not in seen:
                    seen.add(lang)
                    previous.append(lang)
    return [merged[key] for key in order]


def collect(fetch, errors=None):
    """Entries from every source that answers; failures are appended to errors."""
    errors = [] if errors is None else errors
    return _merge(_collect_openrouter(fetch, errors) + _collect_hf(fetch, errors))


def diff(old, new):
    """Entries of new whose (source, id) is not in old."""
    old_keys = {(entry["source"], entry["id"]) for entry in old}
    return [entry for entry in new
            if (entry["source"], entry["id"]) not in old_keys]


def render(entries):
    """Render new entries as markdown."""
    lines = ["# New speech models", ""]
    if not entries:
        lines.append("No new entries.")
        return "\n".join(lines)
    for entry in entries:
        lines.append("## {}/{}".format(entry["source"], entry["id"]))
        lines.append("- Stage: {}".format(entry["stage"]))
        lines.append("- Languages: {}".format(
            ", ".join(entry["languages"]) or "(none)"))
        lines.append("- Free: {}".format(entry["free"]))
        lines.append("- URL: {}".format(entry["url"]))
        lines.append("")
    return "\n".join(lines)


def _urlopen_fetch(url):
    with urlopen(url, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _load_state(state_path):
    if not state_path.exists():
        return []
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return []
    return data if isinstance(data, list) else []


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Watch public model lists for new speech models.")
    parser.add_argument("--state", default=str(DEFAULT_STATE),
                        help="JSON snapshot file (previous snapshot)")
    parser.add_argument("--report", default=str(DEFAULT_REPORT),
                        help="Markdown report path for new entries")
    parser.add_argument("--new-flag", help="file that receives true or false: anything to report")
    args = parser.parse_args(argv)

    state_path = Path(args.state)
    report_path = Path(args.report)

    previous = _load_state(state_path)
    errors = []
    current = collect(_urlopen_fetch, errors)
    added = diff(previous, current) if previous else []  # first run is the baseline

    # State is everything ever seen, so a failed query or a model leaving the
    # trending list is not reported as new again.
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(_merge(previous + current), indent=2) + "\n", encoding="utf-8")

    report = render(added)
    if errors:
        report += "\n\n## Failed queries\n\n" + "\n".join("- " + e for e in errors)
        print("\n".join(errors), file=sys.stderr)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    if args.new_flag:
        Path(args.new_flag).write_text("true" if added or errors else "false", encoding="utf-8")

    print("{} models seen, {} new, {} failed queries".format(len(current), len(added), len(errors)))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
