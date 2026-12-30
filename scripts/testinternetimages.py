from __future__ import annotations

import argparse
import html
import json
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from skerry6.config.settings import InspectionConfig
from skerry6.evaluation.latencymetrics import summarize_latency
from skerry6.pipeline.runner import inspect_image
from skerry6.processing.quality import assess_image_quality
from skerry6.utils.errors import SkerryError
from skerry6.version import __version__

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = f"Skerry6InternetImageTest/{__version__} (noncommercial research test; contact: repository maintainer)"
QUERIES = (
    "concrete crack",
    "bridge crack",
    "wall damage concrete",
    "spalling concrete",
    "road crack",
    "asphalt pavement crack",
    "rust corrosion metal",
    "roof damage",
    "efflorescence wall",
    "concrete wall surface",
    "retaining wall concrete",
    "tunnel concrete lining",
    "pavement surface",
    "drainage ditch concrete",
    "construction concrete wall",
    "corroded steel structure",
    "peeling paint wall",
    "concrete column",
    "concrete beam",
    "building facade concrete",
    "sidewalk crack",
    "parking lot asphalt",
    "dam concrete wall",
    "seawall concrete",
    "brick wall mortar",
    "plaster wall crack",
    "stone wall surface",
    "guardrail rust",
    "pipe corrosion",
    "manhole cover pavement",
    "floor slab concrete",
    "ceiling water stain",
    "roof tile",
    "scaffolding construction",
    "concrete footing",
    "culvert concrete",
    "concrete bridge",
    "highway crack",
    "asphalt road",
    "concrete floor",
    "industrial wall",
    "cement wall",
    "broken concrete",
    "weathered wall",
    "steel bridge",
    "concrete pipe",
    "dam wall",
    "railway concrete",
    "masonry arch",
    "plaster ceiling",
)
ALLOWED_MIME = ("image/jpeg", "image/png")
ALLOWED_LICENSE_PATTERNS = ("cc0", "public domain", "pd-", "cc by", "cc-by")
TAG_PATTERN = re.compile(r"<[^>]+>")


def _get_json(url: str, retries: int = 4) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            time.sleep(0.1)
            with urllib.request.urlopen(request, timeout=25) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return payload if isinstance(payload, dict) else {}
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code == 429:
                time.sleep(min(30.0, 4.0 * (attempt + 1)))
            else:
                time.sleep(1.0 + attempt)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            time.sleep(1.0 + attempt)
    if last_error is not None:
        raise last_error
    return {}


def _clean(text: Any) -> str:
    raw = str(text) if text is not None else ""
    return html.unescape(TAG_PATTERN.sub("", raw)).strip()[:400]


def _license_allowed(short_name: str) -> bool:
    lowered = short_name.strip().lower()
    if not lowered:
        return False
    if "by-nc" in lowered or "nc-" in lowered or " nc" in lowered or "noncommercial" in lowered or "non-commercial" in lowered:
        return False
    if "by-nd" in lowered or "nd-" in lowered or " nd" in lowered or "no derivative" in lowered or "noderivatives" in lowered:
        return False
    return any(pattern in lowered for pattern in ALLOWED_LICENSE_PATTERNS)


def _search_page(query: str, offset: int, limit: int, thumb_width: int = 320) -> tuple[list[dict[str, Any]], int]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "allimages",
        "gaifrom": query,
        "gailimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime|size",
        "iiurlwidth": str(thumb_width),
    }
    url = f"{API}?{urllib.parse.urlencode(params)}"
    payload = _get_json(url)
    pages = (payload.get("query") or {}).get("pages") or {}
    raw_count = len(pages)
    results: list[dict[str, Any]] = []
    for page in pages.values():
        info_list = page.get("imageinfo") or []
        if not info_list:
            continue
        info = info_list[0]
        mime = str(info.get("mime", ""))
        if mime not in ALLOWED_MIME:
            continue
        metadata = info.get("extmetadata") or {}
        license_short = _clean((metadata.get("LicenseShortName") or {}).get("value", ""))
        if not _license_allowed(license_short):
            continue
        thumb_url = str(info.get("thumburl") or info.get("url") or "")
        if not thumb_url:
            continue
        results.append(
            {
                "page_id": page.get("pageid"),
                "title": str(page.get("title", "")),
                "query": query,
                "license_short_name": license_short,
                "license_url": _clean((metadata.get("LicenseUrl") or {}).get("value", "")),
                "artist": _clean((metadata.get("Artist") or {}).get("value", "")),
                "credit": _clean((metadata.get("Credit") or {}).get("value", "")),
                "description_url": str(info.get("descriptionurl") or ""),
                "thumb_url": thumb_url,
                "mime": mime,
                "original_width": info.get("width"),
                "original_height": info.get("height"),
            }
        )
    return results, raw_count


def collect_candidates(target: int, per_query_limit: int = 150, thumb_width: int = 320) -> list[dict[str, Any]]:
    seen: set[str] = set()
    candidates: list[dict[str, Any]] = []
    from_prefixes = [chr(code) for code in range(ord("A"), ord("Z") + 1)] + ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
    for prefix in from_prefixes:
        if len(candidates) >= target:
            break
        try:
            batch, _ = _search_page(prefix, 0, 50, thumb_width)
        except Exception:
            continue
        for item in batch:
            key = str(item.get("page_id")) + "|" + item["thumb_url"]
            if key in seen:
                continue
            seen.add(key)
            candidates.append(item)
            if len(candidates) >= target:
                break
    return candidates


def _download(item: dict[str, Any], directory: Path, index: int, retries: int = 4, delay: float = 0.2) -> tuple[dict[str, Any], Path | None, str | None]:
    request = urllib.request.Request(item["thumb_url"], headers={"User-Agent": USER_AGENT})
    error: str | None = None
    for attempt in range(retries):
        try:
            time.sleep(delay)
            with urllib.request.urlopen(request, timeout=25) as response:
                data = response.read()
            if len(data) < 500:
                raise ValueError("thumbnail too small")
            suffix = ".jpg" if item["mime"] == "image/jpeg" else ".png"
            path = directory / f"image_{index:06d}{suffix}"
            path.write_bytes(data)
            return item, path, None
        except urllib.error.HTTPError as exc:
            error = f"{type(exc).__name__}: {exc}"[:200]
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if exc.code == 429:
                wait_seconds = float(retry_after) if retry_after and retry_after.isdigit() else 3.0 * (attempt + 1)
                time.sleep(min(30.0, wait_seconds))
            else:
                time.sleep(1.0 + attempt)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:200]
            time.sleep(0.5 + attempt)
    return item, None, error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Skerry-6 on openly licensed Wikimedia Commons infrastructure images.")
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--source", choices=("wikimedia", "picsum"), default="wikimedia")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--thumb-width", type=int, default=320)
    parser.add_argument("--report", default=None)
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    count = max(1, int(args.count))
    started = time.perf_counter()
    if args.source == "picsum":
        candidates = [
            {
                "page_id": f"picsum-{index}",
                "title": f"Lorem Picsum seeded image skerry{index}",
                "query": "picsum",
                "license_short_name": "Unsplash License (Lorem Picsum)",
                "license_url": "https://unsplash.com/license",
                "artist": "Lorem Picsum / Unsplash contributor",
                "credit": "https://picsum.photos",
                "description_url": f"https://picsum.photos/seed/skerry{index}",
                "thumb_url": f"https://picsum.photos/seed/skerry{index}/320/240",
                "mime": "image/jpeg",
                "original_width": None,
                "original_height": None,
            }
            for index in range(count)
        ]
        print(f"picsum candidates {len(candidates)}", flush=True)
    else:
        print(f"collecting {count} candidates", flush=True)
        candidates = collect_candidates(count, thumb_width=int(args.thumb_width))
        print(f"candidates {len(candidates)} in {round(time.perf_counter() - started, 2)}s; downloading", flush=True)
    report_path = Path(args.report) if args.report else root / "benchmarks" / "results" / "internetimagestest_latest.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    warnings_count: dict[str, int] = {}
    recommendation_count: dict[str, int] = {}
    license_count: dict[str, int] = {}
    error_count: dict[str, int] = {}
    timings_ms: list[float] = []
    downloaded = 0
    processed = 0
    failed = 0
    config = InspectionConfig(task="surface_segmentation")
    with tempfile.TemporaryDirectory(prefix="skerry6_internet_") as temp_name:
        temp_dir = Path(temp_name)
        if args.source == "picsum":
            max_workers = max(1, int(args.workers))
            retries = 2
            delay = 0.05
        else:
            max_workers = min(2, max(1, int(args.workers)))
            retries = 5
            delay = 0.5
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_download, item, temp_dir, index, retries, delay) for index, item in enumerate(candidates)]
            for finished, future in enumerate(as_completed(futures), start=1):
                item, path, download_error = future.result()
                base = {
                    "title": item["title"],
                    "query": item["query"],
                    "license_short_name": item["license_short_name"],
                    "license_url": item["license_url"],
                    "artist": item["artist"],
                    "description_url": item["description_url"],
                    "thumbnail_url": item["thumb_url"],
                    "original_width": item["original_width"],
                    "original_height": item["original_height"],
                }
                if download_error is not None or path is None:
                    failed += 1
                    error_count["download_failed"] = error_count.get("download_failed", 0) + 1
                    records.append({**base, "status": "download_failed", "error": download_error})
                    continue
                downloaded += 1
                try:
                    image_started = time.perf_counter()
                    with Image.open(path) as opened:
                        rgb = np.asarray(opened.convert("RGB"))
                    quality = assess_image_quality(rgb, task="surface_segmentation")
                    result = inspect_image(path, config)
                    elapsed_ms = (time.perf_counter() - image_started) * 1000.0
                    timings_ms.append(elapsed_ms)
                    processed += 1
                    for code in quality["warnings"]:
                        warnings_count[code] = warnings_count.get(code, 0) + 1
                    recommendation = str(quality["recommendation"])
                    recommendation_count[recommendation] = recommendation_count.get(recommendation, 0) + 1
                    license_key = item["license_short_name"] or "unknown"
                    license_count[license_key] = license_count.get(license_key, 0) + 1
                    records.append(
                        {
                            **base,
                            "status": "processed",
                            "elapsed_ms": round(elapsed_ms, 4),
                            "quality_status": quality["status"],
                            "quality_warnings": quality["warnings"],
                            "recommendation": recommendation,
                            "bundle_id": result.bundle["bundle_id"],
                            "software_version": result.bundle["software_version"],
                            "detection_count": len(result.bundle.get("detections", [])),
                        }
                    )
                except Exception as exc:
                    failed += 1
                    code = f"pipeline_error:{type(exc).__name__}"
                    error_count[code] = error_count.get(code, 0) + 1
                    error_message = exc.message if isinstance(exc, SkerryError) else str(exc)
                    records.append({**base, "status": "failed", "error": f"{type(exc).__name__}: {error_message}"[:300]})
                finally:
                    path.unlink(missing_ok=True)
                if finished % 100 == 0:
                    print(f"progress {finished}/{len(candidates)} processed={processed} failed={failed}", flush=True)
    latency = summarize_latency(timings_ms) if timings_ms else None
    elapsed_total = round(time.perf_counter() - started, 3)
    if latency is not None:
        for key in ("all_samples",):
            latency.pop(key, None)
    report = {
        "software_version": __version__,
        "test": "internet_open_license_images",
        "source": "Wikimedia Commons API allimages list (CC0, public domain, CC BY, CC BY-SA only) OR Lorem Picsum seeded thumbnails (Unsplash License) when --source picsum is selected",
        "selected_source": args.source,
        "fixture_note": "Images are downloaded to a temporary directory and deleted after processing. Images are not committed to the repository. Attribution metadata is preserved per record in this local report. Quality results apply to the downloaded thumbnail resolution, not the original full-resolution files.",
        "thumbnail_width_px": int(args.thumb_width),
        "requested_count": count,
        "candidates_found": len(candidates),
        "downloaded": downloaded,
        "processed": processed,
        "failed": failed,
        "elapsed_total_s": elapsed_total,
        "license_counts": dict(sorted(license_count.items())),
        "warning_counts": dict(sorted(warnings_count.items())),
        "recommendation_counts": dict(sorted(recommendation_count.items())),
        "error_counts": dict(sorted(error_count.items())),
        "latency_ms": latency,
        "records": records,
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {key: report[key] for key in ("software_version", "requested_count", "candidates_found", "downloaded", "processed", "failed", "elapsed_total_s", "license_counts", "recommendation_counts", "error_counts", "latency_ms")}
    summary["report"] = str(report_path)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
