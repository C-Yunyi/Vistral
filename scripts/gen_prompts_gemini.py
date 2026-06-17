#!/usr/bin/env python3
"""
Generate per-video prompts using Gemini API (free tier).

Samples frames from each ego video, sends them to Gemini, and writes
per-take descriptions back into a new CSV.

Setup:
    pip install google-generativeai
    Get free API key at: https://aistudio.google.com  (no credit card needed)

Usage:
    python scripts/gen_prompts_gemini.py \\
        --input  data/training/cooking_exo_ego_train_full.csv \\
        --output data/training/cooking_exo_ego_train_prompted.csv \\
        --api_key YOUR_GEMINI_KEY
        # or:  export GEMINI_API_KEY=YOUR_KEY

    The script resumes automatically if --output already exists
    (skips rows that already have a non-default prompt).

Rate limit: Gemini free tier allows 15 RPM.  The script sleeps 4 s between
requests by default; adjust with --request_interval.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]

# Default prompt used in the CSV before per-video generation
_DEFAULT_PROMPTS = {
    "A person cooking in a kitchen, first-person egocentric view",
    "A person playing basketball, first-person egocentric view",
    "A person repairing a bicycle, first-person egocentric view",
    "A person dancing, first-person egocentric view",
    "A person performing a health procedure, first-person egocentric view",
    "A person playing a musical instrument, first-person egocentric view",
    "A person rock climbing, first-person egocentric view",
    "A person playing soccer, first-person egocentric view",
}

_SYSTEM_PROMPT = """\
You are writing training prompts for a first-person egocentric video generation model.

You will be shown {n} frames sampled from a first-person (egocentric) video.
Write ONE sentence (20–30 words) that describes what is visible from this perspective.

Requirements:
- Start with "A person"
- Be SPECIFIC: name the exact action (not just "cooking" but "chopping onions"), \
the specific objects involved (knife, cutting board, pot), and the environment \
(kitchen counter, gym floor, outdoor field)
- Describe only what is visible from the first-person view — hands, nearby \
objects, the immediate environment
- Do NOT describe camera angles, tripods, or filming equipment
- Do NOT mention "camera" or "video"
- End with ", first-person egocentric view"
- Output ONLY the prompt sentence, nothing else

Good examples:
A person chopping onions on a wooden cutting board beside a gas stove with pots \
and cooking utensils nearby, first-person egocentric view
A person dribbling a soccer ball around orange training cones on an indoor \
artificial turf field, first-person egocentric view
A person tightening a bicycle wheel bolt with a wrench on a concrete workshop \
floor surrounded by tools, first-person egocentric view

Bad examples (too vague):
A person cooking in a kitchen, first-person egocentric view
A person playing soccer, first-person egocentric view"""


def _sample_frames(video_path: str, n: int = 3) -> list[Image.Image]:
    """Return n evenly-spaced RGB frames from a video as PIL Images."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        return []
    indices = [int(round(i * (total - 1) / max(n - 1, 1))) for i in range(n)]
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def _parse_retry_delay(exc: Exception) -> float | None:
    """Extract retryDelay seconds from a 429 error response, if present."""
    try:
        import re
        msg = str(exc)
        # retryDelay is reported as e.g. 'retryDelay': '43s'
        m = re.search(r"'retryDelay':\s*'(\d+(?:\.\d+)?)s'", msg)
        if m:
            return float(m.group(1)) + 2.0  # small buffer
    except Exception:
        pass
    return None


def _call_gemini(client, model_name: str, frames: list[Image.Image], n_frames: int, retries: int = 5) -> str:
    """Send frames to Gemini and return the generated prompt string."""
    system = _SYSTEM_PROMPT.format(n=n_frames)
    contents = [system] + frames
    for attempt in range(retries):
        try:
            response = client.models.generate_content(model=model_name, contents=contents)
            return response.text.strip().strip('"').strip("'")
        except Exception as e:
            suggested = _parse_retry_delay(e)
            wait = suggested if suggested else min(15 * (attempt + 1), 120)
            print(f"    [WARN] Gemini error (attempt {attempt+1}/{retries}): {e}\n"
                  f"    retrying in {wait:.0f}s ...", flush=True)
            time.sleep(wait)
    return ""


def load_existing(output_path: Path, default_prompts: set[str]) -> dict[str, str]:
    """Return {take_name: prompt} for rows that already have a custom prompt."""
    done = {}
    if not output_path.exists():
        return done
    with open(output_path, newline="") as f:
        for row in csv.DictReader(f):
            p = row.get("prompt", "").strip()
            if p and p not in default_prompts:
                done[row["take_name"]] = p
    return done


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--api_key", default="", help="Gemini API key (or set GEMINI_API_KEY)")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model name")
    parser.add_argument("--n_frames", type=int, default=3,
                        help="Frames to sample per video (default 3)")
    parser.add_argument("--video_source", choices=["ego", "exo"], default="ego",
                        help="Which video to sample frames from (default: ego)")
    parser.add_argument("--request_interval", type=float, default=4.0,
                        help="Seconds to sleep between requests (default 4.0 for 15 RPM limit)")
    parser.add_argument("--fallback_to_default", action="store_true",
                        help="If Gemini fails, keep the original default prompt instead of leaving blank")
    return parser.parse_args()


def main():
    args = parse_args()

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        print("ERROR: provide --api_key or set GEMINI_API_KEY environment variable", file=sys.stderr)
        sys.exit(1)

    try:
        from google import genai
    except ImportError:
        print("ERROR: run  pip install google-genai", file=sys.stderr)
        sys.exit(1)

    client = genai.Client(api_key=api_key)
    print(f"Gemini model: {args.model}", flush=True)

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = REPO_ROOT / input_path
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = REPO_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(input_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    print(f"Loaded {len(rows)} rows from {input_path}", flush=True)

    # Resume: skip rows already processed
    done = load_existing(output_path, _DEFAULT_PROMPTS)
    print(f"Already done: {len(done)} takes (will skip)", flush=True)

    # Open output in append mode if resuming, write mode otherwise
    mode = "a" if done else "w"
    out_f = open(output_path, mode, newline="")
    writer = csv.DictWriter(out_f, fieldnames=fieldnames)
    if mode == "w":
        writer.writeheader()

    n_generated = 0
    n_skipped = 0
    n_failed = 0

    for idx, row in enumerate(rows):
        take = row["take_name"]

        if take in done:
            n_skipped += 1
            continue

        video_path = row["ego_video"] if args.video_source == "ego" else row["exo_video"]
        print(f"[{idx+1}/{len(rows)}] {take}", end="  ", flush=True)

        frames = _sample_frames(video_path, args.n_frames)
        if not frames:
            print(f"[WARN] could not read frames from {video_path}", flush=True)
            if args.fallback_to_default:
                writer.writerow(row)
                out_f.flush()
            n_failed += 1
            continue

        prompt = _call_gemini(client, args.model, frames, len(frames))

        if not prompt:
            print("FAILED (empty response)", flush=True)
            if args.fallback_to_default:
                writer.writerow(row)
                out_f.flush()
            n_failed += 1
        else:
            print(f'"{prompt}"', flush=True)
            row["prompt"] = prompt
            writer.writerow(row)
            out_f.flush()
            n_generated += 1

        time.sleep(args.request_interval)

    out_f.close()

    print(f"\nDone.  generated={n_generated}  skipped={n_skipped}  failed={n_failed}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
