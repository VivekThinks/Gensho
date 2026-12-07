"""Measure how fast and how accurate Gensho is on a folder of test pages.

Run from the main Gensho folder with the backend running (venv active):

    python backend/evaluate.py path/to/pages
    python backend/evaluate.py path/to/pages --labels labels.json
    python backend/evaluate.py path/to/pages --translate   # includes the AI step

labels.json says how many real speech bubbles each page has (count them by eye)
and, optionally, how many sound effects:

    {"page1.jpg": {"bubbles": 3, "sfx": 1}, "page2.webp": {"bubbles": 2}}

Everything printed is measured on YOUR pages, so only quote it with that context
(for example "on 40 pages from 3 series").
"""

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))
    return ordered[index]


def summarize(rows: list[dict], labels: dict) -> dict:
    """Turn per-page results into the summary numbers."""
    times = [r["seconds"] for r in rows if r["ok"]]
    summary = {
        "pages": len(rows),
        "failed": sum(1 for r in rows if not r["ok"]),
    }
    if times:
        summary.update(
            mean_seconds=statistics.mean(times),
            median_seconds=statistics.median(times),
            p95_seconds=percentile(times, 95),
        )

    labelled = [r for r in rows if r["ok"] and r["name"] in labels]
    if labelled:
        expected = sum(labels[r["name"]]["bubbles"] for r in labelled)
        found = sum(r["bubbles"] for r in labelled)
        exact = sum(1 for r in labelled if r["bubbles"] == labels[r["name"]]["bubbles"])
        error = sum(abs(r["bubbles"] - labels[r["name"]]["bubbles"]) for r in labelled)
        summary.update(
            labelled_pages=len(labelled),
            expected_bubbles=expected,
            found_bubbles=found,
            exact_pages=exact,
            bubble_count_accuracy=max(0.0, 1 - error / expected) if expected else None,
        )

        sfx = [r for r in labelled if "sfx" in labels[r["name"]]]
        if sfx:
            sfx_expected = sum(labels[r["name"]]["sfx"] for r in sfx)
            sfx_skipped = sum(min(r["skipped"], labels[r["name"]]["sfx"]) for r in sfx)
            summary.update(sfx_expected=sfx_expected, sfx_skipped=sfx_skipped)
    return summary


def run(folder: Path, url: str, translate: bool, labels: dict, workers: int = 1) -> list[dict]:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)

    def one(index: int, path: Path) -> dict:
        started = time.perf_counter()
        row = {"name": path.name, "ok": False, "seconds": 0.0, "bubbles": 0, "skipped": 0}
        try:
            with path.open("rb") as handle:
                response = requests.post(
                    f"{url}/ocr",
                    files={"file": (path.name, handle)},
                    params={"translate": str(translate).lower()},
                    timeout=300,
                )
            row["seconds"] = time.perf_counter() - started
            if response.ok:
                data = response.json()
                row.update(
                    ok=True,
                    bubbles=data["count"],
                    skipped=len(data["skipped"]),
                    translated=data.get("rendered_image") is not None,
                    error=data.get("translation_error"),
                )
            else:
                row["error"] = response.text[:120]
        except requests.RequestException as error:
            row["error"] = str(error)[:120]
        print(
            f"[{index}/{len(files)}] {path.name}: "
            + (f"{row['seconds']:.1f}s, {row['bubbles']} bubbles, {row['skipped']} skipped"
               if row["ok"] else f"FAILED ({row.get('error')})")
        )
        return row

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(one, i, p) for i, p in enumerate(files, start=1)]
        return [f.result() for f in futures]


def report(summary: dict, translate: bool, wall: float = 0.0, workers: int = 1) -> None:
    print("\n=== Gensho results ===")
    print(f"Pages: {summary['pages']} ({summary['failed']} failed)")
    if "mean_seconds" in summary:
        what = "OCR + translation + lettering" if translate else "OCR + bubble detection"
        print(f"Time per page ({what}):")
        print(f"  mean {summary['mean_seconds']:.1f}s   median {summary['median_seconds']:.1f}s"
              f"   95th percentile {summary['p95_seconds']:.1f}s")
    if wall:
        print(f"Whole folder: {wall:.0f}s with {workers} page(s) at a time "
              f"= {wall / max(1, summary['pages']):.1f}s per page effective")
    if "expected_bubbles" in summary:
        print(f"Bubbles found: {summary['found_bubbles']} vs {summary['expected_bubbles']} "
              f"counted by hand on {summary['labelled_pages']} pages")
        print(f"  pages with the exact right count: {summary['exact_pages']}/{summary['labelled_pages']}")
        if summary.get("bubble_count_accuracy") is not None:
            print(f"  bubble count accuracy: {summary['bubble_count_accuracy']:.0%}")
    if "sfx_expected" in summary:
        print(f"Sound effects skipped: {summary['sfx_skipped']} of {summary['sfx_expected']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--translate", action="store_true", help="include the AI translation step")
    parser.add_argument("--workers", type=int, default=1, help="pages sent at the same time (like the extension)")
    args = parser.parse_args()

    label_data = json.loads(args.labels.read_text(encoding="utf-8")) if args.labels else {}
    started = time.perf_counter()
    results = run(args.folder, args.url, args.translate, label_data, args.workers)
    report(summarize(results, label_data), args.translate, time.perf_counter() - started, args.workers)