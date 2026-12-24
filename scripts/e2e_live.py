#!/usr/bin/env python3
"""End-to-end run of the real server: Piper speaks sentences, they are streamed to /ws at real time,
and the captions, translation, translated audio and delays are scored and saved.

  .venv/bin/python scripts/e2e_live.py --pairs en-sk sk-en cs-en en-cs --out documentation/evidence/<date>

Synthesised input is clean and accent-free, so recognition scores here are optimistic. They catch
breakage and compare configurations; they are not accuracy on real speech.
"""
import argparse
import datetime
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SENTENCES = {
    "en": ["Good morning and welcome to our online conference.",
           "Today I will present the results of my research project.",
           "The system translates speech in real time.",
           "Please write your questions in the chat.",
           "We will discuss them at the end of the session.",
           "Thank you very much for your attention."],
    "sk": ["Dobré ráno a vitajte na našej online konferencii.",
           "Dnes predstavím výsledky môjho výskumného projektu.",
           "Systém prekladá reč v reálnom čase.",
           "Svoje otázky píšte prosím do četu.",
           "Budeme o nich diskutovať na konci stretnutia.",
           "Veľmi pekne ďakujem za pozornosť."],
    "cs": ["Dobré ráno a vítejte na naší online konferenci.",
           "Dnes představím výsledky svého výzkumného projektu.",
           "Systém překládá řeč v reálném čase.",
           "Své otázky prosím pište do chatu.",
           "Budeme o nich diskutovat na konci setkání.",
           "Velice děkuji za pozornost."],
}
VOICES = {"en": "en_US-john-medium", "sk": "sk_SK-lili-medium", "cs": "cs_CZ-jirka-medium"}
PIPER_DIR = ROOT / "backend/tts/piper_models"
PAUSE_S = 1.0


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize(reference).split(), normalize(hypothesis).split()
    row = list(range(len(hyp) + 1))
    for i, word in enumerate(ref, 1):
        diagonal, row[0] = row[0], i
        for j, other in enumerate(hyp, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (word != other))
    return round(row[-1] / max(len(ref), 1), 4)


def speak(lang: str, path: Path, sentences=None) -> None:
    """Write sentences (default: the test set for `lang`) to a WAV, with a pause after each."""
    sentences = sentences or SENTENCES[lang]
    from piper import PiperVoice

    voice = PiperVoice.load(str(PIPER_DIR / f"{VOICES[lang]}.onnx"))
    with wave.open(str(path), "wb") as out:
        for i, sentence in enumerate(sentences):
            part = path.with_suffix(f".{i}.wav")
            with wave.open(str(part), "wb") as one:
                voice.synthesize_wav(sentence, one)
            with wave.open(str(part), "rb") as one:
                if i == 0:
                    out.setparams(one.getparams())
                out.writeframes(one.readframes(one.getnframes()))
                out.writeframes(b"\x00" * int(one.getframerate() * PAUSE_S) * one.getsampwidth())
            part.unlink()


def transcribe(path: Path, lang: str, model_dir: Path) -> str:
    from faster_whisper import WhisperModel

    model = WhisperModel(str(model_dir), device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(path), language=lang, beam_size=5, condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segments)


def get(base: str, path: str):
    with urllib.request.urlopen(base + path, timeout=10) as response:
        return json.loads(response.read())


def run_pair(pair: str, base: str, tts: str, work: Path, checker: Path) -> dict:
    src, tgt = pair.split("-")
    clip, audio, report = work / f"{pair}-in.wav", work / f"{pair}-out.wav", work / f"{pair}.json"
    speak(src, clip)
    subprocess.run([sys.executable, str(ROOT / "scripts/live/paced_replay.py"), str(clip), "--base", base,
                    "--src", src, "--tgt", tgt, "--tts", tts, "--seconds", "300", "--tail", "3", "--settle", "4",
                    "--rates", "1.0", "adaptive", "--out", str(report), "--audio-out", str(audio)],
                   check=True, stdout=subprocess.DEVNULL, timeout=600)
    data = json.loads(report.read_text())
    events = data["events"]
    heard = " ".join(e["text"] for e in events if e["type"] == "transcription_result")
    translated = " ".join(e["text"] for e in events if e["type"] == "translation_result")
    spoken = transcribe(audio, tgt, checker) if audio.exists() else ""
    rate, adaptive = data["rates"]["1.0"], data["rates"]["adaptive"]
    control = None
    if translated:  # the same voice reading the whole translation: how much of the mismatch is the checker's own
        whole = work / f"{pair}-control.wav"
        speak(tgt, whole, [translated])
        control = wer(translated, transcribe(whole, tgt, checker))
    with wave.open(str(clip)) as one:
        input_s = round(one.getnframes() / one.getframerate(), 1)
    return {
        "pair": pair,
        "input": " ".join(SENTENCES[src]),
        "recognised": heard,
        "translated": translated,
        "heard_back_from_audio": spoken,
        "stt_wer": wer(" ".join(SENTENCES[src]), heard),
        "audio_vs_translation_wer": wer(translated, spoken) if translated else None,
        "checker_control_wer": control,
        "input_s": input_s,
        "output_audio_s": round(sum(e.get("seconds", 0) for e in events if e["type"] == "tts_audio"), 1),
        "lag_median_adaptive_s": adaptive["lag_median_s"],
        "lag_p90_adaptive_s": adaptive["lag_p90_s"],
        "segments": rate["segments"],
        "segments_with_audio": rate["with_audio"],
        "lag_median_s": rate["lag_median_s"],
        "lag_p90_s": rate["lag_p90_s"],
        "lag_max_s": rate["lag_max_s"],
        "errors": [e.get("message") for e in events if e["type"] == "error"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pairs", nargs="+", default=["en-sk", "sk-en", "cs-en", "en-cs"])
    parser.add_argument("--base", default="http://127.0.0.1:8013")
    parser.add_argument("--tts", default="piper")
    parser.add_argument("--label", default="local-default")
    parser.add_argument("--checker", default="ct2_models/whisper-small", help="Whisper model that re-reads the output audio")
    parser.add_argument("--out", help="folder for the report (default documentation/evidence/<today>)")
    args = parser.parse_args()
    today = datetime.date.today().isoformat()
    out = Path(args.out or ROOT / "documentation/evidence" / today)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="bp-e2e-"))
    checker = ROOT / args.checker
    if not (checker / "model.bin").is_file():
        checker = Path(os.path.realpath(checker))
    results = []
    for pair in args.pairs:
        started = time.time()
        try:
            results.append(run_pair(pair, args.base, args.tts, work, checker))
        except Exception as error:  # one broken direction must not hide the others
            results.append({"pair": pair, "failed": f"{type(error).__name__}: {error}"})
        print(f"{pair}: {round(time.time() - started)} s "
              + json.dumps({k: v for k, v in results[-1].items()
                            if k not in ("input", "recognised", "translated", "heard_back_from_audio")}))
    report = {
        "date": today, "label": args.label, "tts": args.tts, "input": "Piper-synthesised speech",
        "checker": args.checker, "machine": f"{platform.platform()} {platform.machine()}",
        "server_config": get(args.base, "/api/config").get("config"), "results": results,
    }
    target = out / f"e2e_{args.label}.json"
    target.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved {target}; audio and raw events in {work}")
    return 1 if any("failed" in r or r.get("errors") for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
