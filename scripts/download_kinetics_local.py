"""Local Kinetics downloader for 4D-ST-HKA (6-class unarmed martial arts benchmark).

Downloads the Kinetics-400 / Kinetics-700 classes locally so YouTube does not
bot-block Colab IPs:
  - HighKick      : Kinetics-400/700 "high kick"     (target 250)
  - SideKick      : Kinetics-400/700 "side kick"     (target 250)
  - Capoeira      : Kinetics-400/700 "capoeira"      (target 310, balances QC pass rate)
  - PunchingBag   : Kinetics-400/700 "punching bag"  (target 120, supplements UCF101 BoxingPunchingBag)
  - TaiChi        : Kinetics-400/700 "tai chi"       (target 60, supplements UCF101 TaiChi)

(SpeedBag is extracted directly from UCF101 BoxingSpeedBag inside Colab.)

Saves 10 s mp4 clips (<= 480p) into:
  implementation/kinetics_videos/<Class>/<youtube_id>__<t0>_<t1>.mp4
and packs them into:
  implementation/kinetics_videos.zip
Upload kinetics_videos.zip into Google Drive at:
  MyDrive/4D_ST_HKA/kinetics_videos.zip
then run Train_4D_ST_HKA_Real_Dataset.ipynb on T4 GPU.
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import imageio_ffmpeg
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "kinetics_videos"
DEFAULT_CACHE = HERE / "kinetics_cache" / "kinetics_martial_arts_v2_annotations.csv"
DEFAULT_ZIP = HERE / "kinetics_videos.zip"

ANNOTATIONS = [
    ("k400", "https://s3.amazonaws.com/kinetics/400/annotations/train.csv"),
    ("k400", "https://s3.amazonaws.com/kinetics/400/annotations/val.csv"),
    ("k700", "https://s3.amazonaws.com/kinetics/700_2020/annotations/train.csv"),
    ("k700", "https://s3.amazonaws.com/kinetics/700_2020/annotations/val.csv"),
]

KINETICS_MAP = {
    "HighKick": ["high kick"],
    "SideKick": ["side kick"],
    "Capoeira": ["capoeira"],
    "PunchingBag": ["punching bag"],
    "TaiChi": ["tai chi"],
}
KINETICS_TARGET = {"HighKick": 250, "SideKick": 250, "Capoeira": 310, "PunchingBag": 120, "TaiChi": 60}
WANTED_LABELS = sorted({lbl for lbls in KINETICS_MAP.values() for lbl in lbls})


def _fetch_csv_bytes(url: str, timeout: int = 30) -> bytes:
    import io
    import urllib.request

    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                buf = io.BytesIO()
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    buf.write(chunk)
                return buf.getvalue()
        except Exception as exc:
            last_err = exc
            print(f"  retry {attempt}/3 for {url}: {exc}", flush=True)
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def load_annotations(cache_csv: Path) -> pd.DataFrame:
    import io

    if cache_csv.exists():
        print(f"Using cached annotations: {cache_csv}", flush=True)
        return pd.read_csv(cache_csv)
    dfs = []
    for src, url in ANNOTATIONS:
        print(f"Downloading annotations: {url}", flush=True)
        raw = _fetch_csv_bytes(url, timeout=30)
        df = pd.read_csv(io.BytesIO(raw))
        df = df[df["label"].isin(WANTED_LABELS)].copy()
        df["source"] = src
        dfs.append(df)
        print(f"  matched {len(df)} rows", flush=True)
    merged = pd.concat(dfs, ignore_index=True)
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(cache_csv, index=False)
    return merged


def count_mp4(folder: Path) -> int:
    return len(list(folder.glob("*.mp4")))


def download_clip(
    ytid: str,
    t0: int,
    t1: int,
    out_path: Path,
    ffmpeg_exe: str,
    cookies: str | None,
    cookies_from_browser: str | None,
) -> tuple[bool, str]:
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--quiet",
        "--no-warnings",
        "--socket-timeout",
        "20",
        "--retries",
        "2",
        "--ffmpeg-location",
        ffmpeg_exe,
        "-f",
        "mp4[height<=480]/bestvideo[height<=480]+bestaudio/best[height<=480]/best",
        "--merge-output-format",
        "mp4",
        "--download-sections",
        f"*{t0}-{t1}",
        "--force-keyframes-at-cuts",
        "-o",
        str(out_path),
        f"https://www.youtube.com/watch?v={ytid}",
    ]
    if cookies:
        cmd.extend(["--cookies", cookies])
    elif cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired:
        if out_path.exists():
            out_path.unlink(missing_ok=True)
        return False, "timeout"

    if out_path.exists() and out_path.stat().st_size > 10_000:
        return True, ""

    if out_path.exists():
        out_path.unlink(missing_ok=True)
    msg = (proc.stderr or proc.stdout or "").strip().splitlines()
    return False, (msg[-1] if msg else f"exit={proc.returncode}")


def pack_zip(out_root: Path, zip_path: Path) -> None:
    files = sorted(p for cls in KINETICS_MAP for p in (out_root / cls).glob("*.mp4"))
    if not files:
        print("No mp4 files found; skipping zip creation.")
        return
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in files:
            zf.write(p, arcname=f"{p.parent.name}/{p.name}")
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\nPacked {len(files)} clips -> {zip_path} ({size_mb:.1f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Download 4D-ST-HKA Kinetics classes locally.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit-per-class", type=int, default=None, help="Override target count per class (e.g. 5 for test)")
    ap.add_argument("--cookies", type=str, default=None, help="Path to exported cookies.txt")
    ap.add_argument("--cookies-from-browser", type=str, default=None, help="e.g. chrome, edge, firefox")
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()

    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        print("yt-dlp not installed in this environment. Install with: uv pip install yt-dlp", file=sys.stderr)
        return 2

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    print(f"Using ffmpeg: {ffmpeg_exe}", flush=True)
    ann = load_annotations(DEFAULT_CACHE)

    bot_blocks = 0
    for cls, labels in KINETICS_MAP.items():
        cls_dir = args.out_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        target = args.limit_per_class or KINETICS_TARGET[cls]
        have = count_mp4(cls_dir)
        if have >= target:
            print(f"{cls:14s}: already have {have} / {target} clips")
            continue

        rows = ann[ann["label"].isin(labels)].copy()
        rows["k400_first"] = (rows["source"] != "k400").astype(int)
        rows = rows.sort_values("k400_first").drop_duplicates("youtube_id")
        print(f"\n{cls}: {len(rows)} candidate rows | have {have} | target {target}")
        cand = rows.sample(frac=1.0, random_state=0).itertuples()

        ok = fail = 0
        sample_errs: list[str] = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            while have + ok < target:
                batch = [next(cand, None) for _ in range(args.workers * 2)]
                batch = [r for r in batch if r is not None]
                if not batch:
                    break
                futs = {}
                for r in batch:
                    out_p = cls_dir / f"{r.youtube_id}__{int(r.time_start):06d}_{int(r.time_end):06d}.mp4"
                    if out_p.exists() and out_p.stat().st_size > 10_000:
                        continue
                    futs[
                        ex.submit(
                            download_clip,
                            r.youtube_id,
                            int(r.time_start),
                            int(r.time_end),
                            out_p,
                            ffmpeg_exe,
                            args.cookies,
                            args.cookies_from_browser,
                        )
                    ] = out_p
                for fut in as_completed(futs):
                    success, err = fut.result()
                    if success:
                        ok += 1
                    else:
                        fail += 1
                        if len(sample_errs) < 3 and err:
                            sample_errs.append(err)
                        if "Sign in to confirm" in err or "bot" in err.lower():
                            bot_blocks += 1
                print(
                    f"  [{cls}] +{ok} new, {fail} unavailable, total {have + ok}/{target}",
                    flush=True,
                )
                if ok == 0 and fail >= 24:
                    print(f"  [stop] 24 failures with 0 successes for {cls}. Sample errors: {sample_errs}")
                    if bot_blocks:
                        print("  Tip: pass --cookies-from-browser chrome (or edge), or --cookies path/to/cookies.txt")
                    break

    print("\nFinal counts:")
    for cls in KINETICS_MAP:
        print(f"  {cls:14s}: {count_mp4(args.out_dir / cls)} clips")

    if not args.no_zip:
        pack_zip(args.out_dir, args.zip_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
