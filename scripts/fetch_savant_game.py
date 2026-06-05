"""Download every pitch from one starter's outing as per-pitch MP4 clips
plus a labels CSV ready for the PitchTell pipeline.

Sources used (no auth required):
  - https://statsapi.mlb.com/api/v1/schedule  (game lookup)
  - https://baseballsavant.mlb.com/gf?game_pk=...  (per-pitch Statcast labels + play_ids)
  - https://baseballsavant.mlb.com/sporty-videos?playId=...  (HTML page with <source src> MP4 URL)
  - https://sporty-clips.mlb.com/...mp4  (the actual clip; needs a referer header)

Usage:
  python scripts/fetch_savant_game.py --game-pk 822820 --pitcher-id 702056 --out samples/yesavage_2026_05_09
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Ensure we can import from project root regardless of cwd.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402

UA = "Mozilla/5.0 (compatible; PitchTell-research/0.1)"
REFERER = "https://baseballsavant.mlb.com/"
SAVANT_GF = "https://baseballsavant.mlb.com/gf?game_pk={game_pk}"
SPORTY_PAGE = "https://baseballsavant.mlb.com/sporty-videos?playId={play_id}"
SLEEP_BETWEEN = 0.4  # politeness

_SOURCE_RE = re.compile(r"<source[^>]*src=[\"']([^\"']+\.mp4[^\"']*)", re.IGNORECASE)


def http_get(url: str, referer: str | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    if referer:
        req.add_header("Referer", referer)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def fetch_pitches_for_pitcher(game_pk: int, pitcher_id: int) -> list[dict]:
    raw = http_get(SAVANT_GF.format(game_pk=game_pk))
    data = json.loads(raw.decode("utf-8"))
    for side in ("home_pitchers", "away_pitchers"):
        if str(pitcher_id) in data.get(side, {}):
            return data[side][str(pitcher_id)]
    raise SystemExit(
        f"pitcher_id {pitcher_id} not found in game {game_pk}. "
        f"Available IDs: home={list(data.get('home_pitchers',{}).keys())} "
        f"away={list(data.get('away_pitchers',{}).keys())}"
    )


def resolve_clip_url(play_id: str) -> str | None:
    html = http_get(SPORTY_PAGE.format(play_id=play_id)).decode("utf-8", errors="ignore")
    m = _SOURCE_RE.search(html)
    return m.group(1) if m else None


def download(url: str, dest: Path) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": REFERER})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as f:
        size = 0
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            size += len(chunk)
    return size


def video_frame_count(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch one pitcher's outing(s) as per-pitch clips.")
    ap.add_argument("--game-pk", type=int, action="append", required=True,
                    help="Repeat for multi-game pool: --game-pk 776585 --game-pk 776645 ...")
    ap.add_argument("--pitcher-id", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True, help="Output directory.")
    ap.add_argument("--limit", type=int, default=0, help="Max pitches total (0 = all).")
    args = ap.parse_args()

    out_dir = args.out
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    # Pool pitches across all requested games, tagging each with its game date
    # so multi-game datasets stay auditable.
    pitches: list[dict] = []
    for gpk in args.game_pk:
        try:
            game_pitches = fetch_pitches_for_pitcher(gpk, args.pitcher_id)
        except SystemExit as exc:
            print(f"  game_pk={gpk}: {exc}", flush=True)
            continue
        for p in game_pitches:
            p["_game_pk"] = gpk
        pitches.extend(game_pitches)
        print(f"  game_pk={gpk}: {len(game_pitches)} pitches", flush=True)

    if not pitches:
        raise SystemExit("no pitches found across the requested games")
    if args.limit:
        pitches = pitches[: args.limit]
    pitcher_name = pitches[0]["pitcher_name"]
    print(f"{pitcher_name}: {len(pitches)} total pitches across {len(args.game_pk)} game(s)", flush=True)

    rows: list[dict] = []
    for i, p in enumerate(pitches, start=1):
        # pitch_id used by our pipeline is a 1-based integer; we keep a separate
        # column for the MLB play_id so the mapping is auditable.
        pitch_id = i
        clip_path = clips_dir / f"{pitch_id}.mp4"
        if not clip_path.exists():
            mp4 = resolve_clip_url(p["play_id"])
            if not mp4:
                print(f"  [{i:3d}] play_id={p['play_id']} no clip URL found — skipping", flush=True)
                continue
            try:
                size = download(mp4, clip_path)
            except (urllib.error.HTTPError, urllib.error.URLError) as exc:
                print(f"  [{i:3d}] download failed: {exc}", flush=True)
                continue
            print(f"  [{i:3d}] {p['pitch_name']:18s} {size/1024:.0f} KB  -> {clip_path.name}", flush=True)
            time.sleep(SLEEP_BETWEEN)
        else:
            print(f"  [{i:3d}] {p['pitch_name']:18s} cached -> {clip_path.name}", flush=True)

        frame_count = video_frame_count(clip_path)
        if frame_count <= 1:
            print(f"  [{i:3d}] WARN: frame_count={frame_count} — removing", flush=True)
            clip_path.unlink(missing_ok=True)
            continue

        rows.append({
            "pitch_id": pitch_id,
            "start_frame": 0,
            "end_frame": frame_count,
            "pitch_type": p["pitch_type"],
            "pitch_name": p["pitch_name"],
            "play_id": p["play_id"],
            "game_pk": p.get("_game_pk"),
            "inning": p["inning"],
            "balls": p["pre_balls"],
            "strikes": p["pre_strikes"],
            "velocity": p.get("start_speed"),
            "batter_hand": p.get("stand"),
        })

    labels_csv = out_dir / "labels.csv"
    with labels_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {labels_csv} ({len(rows)} pitches)")


if __name__ == "__main__":
    main()
