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

from skerry6.config.settings import InspectionConfig
from skerry6.datasets.licensecheck import ALLOWLIST_VERSION, qualify_image_license
from skerry6.evaluation.latencymetrics import summarize_latency
from skerry6.pipeline.runner import inspect_image
from skerry6.utils.errors import SkerryError
from skerry6.version import __version__

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = f"Skerry6InternetImageTest/{__version__} (noncommercial research test; contact: repository maintainer)"
ALLOWED_MIME = ("image/jpeg", "image/png")
TAG_PATTERN = re.compile(r"<[^>]+>")
MAX_DOWNLOAD_BYTES = 32 * 1024 * 1024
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
    "corroded steel structure",
    "peeling paint wall",
    "concrete column",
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
    "floor slab concrete",
    "roof tile",
    "concrete footing",
    "culvert concrete",
    "concrete bridge",
)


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


def _license_allowed(short_name: str, license_url: str = "") -> bool:
    return bool(qualify_image_license({"license_short_name": short_name, "license_url": license_url}, source="wikimedia")["qualified"])


def _parse_pages(payload: dict[str, Any], query: str, thumb_width: int) -> tuple[list[dict[str, Any]], int]:
    pages = (payload.get("query") or {}).get("pages") or {}
    page_values = list(pages.values()) if isinstance(pages, dict) else list(pages)
    raw_count = len(page_values)
    results: list[dict[str, Any]] = []
    for page in page_values:
        info_list = page.get("imageinfo") or []
        if not info_list:
            continue
        info = info_list[0]
        mime = str(info.get("mime", ""))
        if mime not in ALLOWED_MIME:
            continue
        metadata = info.get("extmetadata") or {}
        license_short = _clean((metadata.get("LicenseShortName") or {}).get("value", ""))
        license_url = _clean((metadata.get("LicenseUrl") or {}).get("value", ""))
        check = qualify_image_license({"license_short_name": license_short, "license_url": license_url}, source="wikimedia")
        if not check["qualified"]:
            continue
        thumb_url = str(info.get("thumburl") or "")
        original_width = info.get("width")
        if not thumb_url:
            continue
        if original_width is not None and int(original_width) <= int(thumb_width):
            continue
        results.append(
            {
                "page_id": page.get("pageid"),
                "title": str(page.get("title", "")),
                "query": query,
                "license_short_name": license_short,
                "license_url": license_url,
                "artist": _clean((metadata.get("Artist") or {}).get("value", "")),
                "credit": _clean((metadata.get("Credit") or {}).get("value", "")),
                "description_url": str(info.get("descriptionurl") or ""),
                "thumb_url": thumb_url,
                "mime": mime,
                "original_width": info.get("width"),
                "original_height": info.get("height"),
                "source": "wikimedia",
            }
        )
    return results, raw_count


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
    payload = _get_json(f"{API}?{urllib.parse.urlencode(params)}")
    return _parse_pages(payload, query, thumb_width)


def _search_term(term: str, limit: int, thumb_width: int = 320) -> tuple[list[dict[str, Any]], int]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"{term} filetype:bitmap",
        "gsrnamespace": "6",
        "gsrlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime|size",
        "iiurlwidth": str(thumb_width),
    }
    payload = _get_json(f"{API}?{urllib.parse.urlencode(params)}")
    return _parse_pages(payload, term, thumb_width)


def collect_candidates(target: int, per_query_limit: int = 150, thumb_width: int = 320) -> list[dict[str, Any]]:
    seen: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for term in QUERIES:
        if len(candidates) >= target:
            break
        try:
            batch, _ = _search_term(term, 50, thumb_width)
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
            with urllib.request.urlopen(request, timeout=40) as response:
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise ValueError("image download exceeds test size cap")
                    chunks.append(chunk)
                data = b"".join(chunks)
            if len(data) < 500:
                raise ValueError("image download too small")
            suffix = ".jpg" if item["mime"] == "image/jpeg" else ".png"
            path = directory / f"image_{index:06d}{suffix}"
            path.write_bytes(data)
            return item, path, None
        except urllib.error.HTTPError as exc:
            error = f"{type(exc).__name__}: {exc}"[:200]
            if attempt >= retries - 1:
                break
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if exc.code == 429:
                wait_seconds = float(retry_after) if retry_after and retry_after.isdigit() else 3.0 * (attempt + 1)
                time.sleep(min(12.0, wait_seconds))
            else:
                time.sleep(1.0 + attempt)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:200]
            time.sleep(0.5 + attempt)
    return item, None, error


def _base_record(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": item["title"],
        "query": item["query"],
        "source": item.get("source", "wikimedia"),
        "license_short_name": item["license_short_name"],
        "license_url": item["license_url"],
        "artist": item["artist"],
        "description_url": item["description_url"],
        "image_url": item["thumb_url"],
        "original_width": item["original_width"],
        "original_height": item["original_height"],
    }


def _process_candidate(
    item: dict[str, Any],
    directory: Path,
    index: int,
    retries: int,
    delay: float,
    config: InspectionConfig,
    source: str,
) -> dict[str, Any]:
    base = _base_record(item)
    _, path, download_error = _download(item, directory, index, retries, delay)
    if download_error is not None or path is None:
        return {**base, "status": "download_failed", "error": download_error}
    check = qualify_image_license(item, source=source)
    if not check["qualified"]:
        path.unlink(missing_ok=True)
        return {**base, "status": "license_rejected", "license_check": check, "error": check["reason"]}
    try:
        image_started = time.perf_counter()
        result = inspect_image(path, config)
        elapsed_ms = (time.perf_counter() - image_started) * 1000.0
        bundle = result.bundle
        quality = bundle["quality"]
        asset = bundle["asset"]
        return {
            **base,
            "status": "processed",
            "license_check": check,
            "elapsed_ms": round(elapsed_ms, 4),
            "total_ms": bundle["processing_timestamps"]["total_ms"],
            "stage_timings_ms": bundle["processing_timestamps"]["stage_timings_ms"],
            "quality_status": quality["status"],
            "quality_warnings": quality["warnings"],
            "recommendation": str(quality["recommendation"]),
            "bundle_id": bundle["bundle_id"],
            "software_version": bundle["software_version"],
            "detection_count": len(bundle.get("detections", [])),
            "source_width": asset["source_width"],
            "source_height": asset["source_height"],
            "working_width": asset["working_width"],
            "working_height": asset["working_height"],
            "preview_applied": bool(asset.get("preview_applied", False)),
            "working_scale": asset.get("working_scale", 1.0),
        }
    except Exception as exc:
        code = f"pipeline_error:{type(exc).__name__}"
        error_message = exc.message if isinstance(exc, SkerryError) else str(exc)
        return {**base, "status": "failed", "license_check": check, "error_code": code, "error": f"{type(exc).__name__}: {error_message}"[:300]}
    finally:
        path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Skerry-6 on openly licensed Wikimedia Commons infrastructure images.")
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--source", choices=("wikimedia", "picsum"), default="wikimedia")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--thumb-width", type=int, default=320)
    parser.add_argument("--image-width", type=int, default=None)
    parser.add_argument("--image-height", type=int, default=None)
    parser.add_argument("--preset", choices=("fast", "balanced", "full"), default="balanced")
    parser.add_argument("--scan-max-edge", type=int, default=1600)
    parser.add_argument("--report", default=None)
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    count = max(1, int(args.count))
    started = time.perf_counter()
    if args.source == "picsum":
        image_width = int(args.image_width or 320)
        image_height = int(args.image_height or 240)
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
                "thumb_url": f"https://picsum.photos/seed/skerry{index}/{image_width}/{image_height}",
                "mime": "image/jpeg",
                "original_width": image_width,
                "original_height": image_height,
                "source": "picsum",
            }
            for index in range(count)
        ]
        print(f"picsum candidates {len(candidates)} {image_width}x{image_height}", flush=True)
    else:
        print(f"collecting {count} candidates", flush=True)
        candidates = collect_candidates(count, thumb_width=int(args.thumb_width))
        print(f"candidates {len(candidates)} in {round(time.perf_counter() - started, 2)}s; downloading", flush=True)
    report_path = Path(args.report) if args.report else root / "benchmarks" / "results" / "internetimagestest_latest.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    config = InspectionConfig(task="surface_segmentation", preset=args.preset, scan_max_edge=int(args.scan_max_edge))
    if args.source == "picsum":
        max_workers = max(1, int(args.workers))
        retries = 2
        delay = 0.05
    else:
        max_workers = min(2, max(1, int(args.workers)))
        retries = 5
        delay = 0.5
    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="skerry6_internet_") as temp_name:
        temp_dir = Path(temp_name)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(_process_candidate, item, temp_dir, index, retries, delay, config, args.source)
                for index, item in enumerate(candidates)
            ]
            for finished, future in enumerate(as_completed(futures), start=1):
                record = future.result()
                records.append(record)
                if finished % 100 == 0 or finished == len(candidates):
                    processed_now = sum(1 for entry in records if entry["status"] == "processed")
                    failed_now = sum(1 for entry in records if entry["status"] == "download_failed" or entry["status"] == "failed")
                    print(f"progress {finished}/{len(candidates)} processed={processed_now} failed={failed_now}", flush=True)
    timings_ms = [float(entry["elapsed_ms"]) for entry in records if entry["status"] == "processed"]
    warnings_count: dict[str, int] = {}
    recommendation_count: dict[str, int] = {}
    license_count: dict[str, int] = {}
    error_count: dict[str, int] = {}
    resolution_count: dict[str, int] = {}
    license_reason_count: dict[str, int] = {}
    qualified_count = 0
    rejected_count = 0
    downloaded = 0
    processed = 0
    failed = 0
    for entry in records:
        status = entry["status"]
        if status in ("processed", "failed", "license_rejected"):
            downloaded += 1
        if status == "processed":
            processed += 1
            for code in entry["quality_warnings"]:
                warnings_count[code] = warnings_count.get(code, 0) + 1
            recommendation = str(entry["recommendation"])
            recommendation_count[recommendation] = recommendation_count.get(recommendation, 0) + 1
            license_key = entry["license_short_name"] or "unknown"
            license_count[license_key] = license_count.get(license_key, 0) + 1
            resolution_key = f"{entry['working_width']}x{entry['working_height']}"
            resolution_count[resolution_key] = resolution_count.get(resolution_key, 0) + 1
            check = entry.get("license_check") or {}
            if check.get("qualified"):
                qualified_count += 1
            else:
                rejected_count += 1
        elif status == "license_rejected":
            rejected_count += 1
            check = entry.get("license_check") or {}
            reason = str(check.get("reason", "unknown"))
            license_reason_count[reason] = license_reason_count.get(reason, 0) + 1
        else:
            failed += 1
            code = str(entry.get("error_code") or "download_failed")
            error_count[code] = error_count.get(code, 0) + 1
    latency = summarize_latency(timings_ms) if timings_ms else None
    elapsed_total = round(time.perf_counter() - started, 3)
    if latency is not None:
        latency.pop("all_samples", None)
    report = {
        "software_version": __version__,
        "test": "internet_open_license_images",
        "source": "Wikimedia Commons API allimages list (explicit runtime license qualification allowlist) or Lorem Picsum seeded images (declared Unsplash License) when --source picsum is selected",
        "selected_source": args.source,
        "pipeline_preset": args.preset,
        "scan_max_edge": int(args.scan_max_edge),
        "fixture_note": "Images are downloaded to a temporary directory and deleted after processing. Images are not committed to the repository. Attribution metadata is preserved per record in this local report. Quality results apply to the downloaded resolution, not the original full-resolution files unless requested through API thumbnail width.",
        "thumbnail_width_px": int(args.thumb_width),
        "picsum_width_px": int(args.image_width or 320) if args.source == "picsum" else None,
        "picsum_height_px": int(args.image_height or 240) if args.source == "picsum" else None,
        "requested_count": count,
        "candidates_found": len(candidates),
        "downloaded": downloaded,
        "processed": processed,
        "failed": failed,
        "license_rejected": rejected_count,
        "elapsed_total_s": elapsed_total,
        "license_qualification": {
            "allowlist_version": ALLOWLIST_VERSION,
            "runtime_checked_processed": processed,
            "qualified_processed": qualified_count,
            "rejected": rejected_count,
            "rejection_reasons": dict(sorted(license_reason_count.items())),
        },
        "license_counts": dict(sorted(license_count.items())),
        "resolution_counts": dict(sorted(resolution_count.items())),
        "warning_counts": dict(sorted(warnings_count.items())),
        "recommendation_counts": dict(sorted(recommendation_count.items())),
        "error_counts": dict(sorted(error_count.items())),
        "latency_ms": latency,
        "records": records,
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {key: report[key] for key in ("software_version", "selected_source", "pipeline_preset", "requested_count", "candidates_found", "downloaded", "processed", "failed", "license_rejected", "elapsed_total_s", "license_qualification", "resolution_counts", "recommendation_counts", "error_counts", "latency_ms")}
    summary["report"] = str(report_path)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
