"""Local creative inspection for campaign images and video frames."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import io
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from evidence import format_ms_range
from loaders import DatasetStore, find_repo_root
from schemas import RequestRecord


MAX_IMAGE_EDGE = 1280
_VISION_CACHE_LOCK = threading.Lock()
_VISION_CACHES: dict[Path, tuple[tuple[int, int] | None, dict[str, Any]]] = {}


def _read_bytes_shared(path: Path) -> bytes:
    """Read file bytes allowing concurrent Windows os.replace (FILE_SHARE_DELETE)."""
    if os.name != "nt":
        return path.read_bytes()
    kernel32 = ctypes.windll.kernel32
    GENERIC_READ = 0x80000000
    FILE_SHARE_ALL = 0x00000001 | 0x00000002 | 0x00000004
    OPEN_EXISTING = 3
    FILE_ATTRIBUTE_NORMAL = 0x80
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    kernel32.CreateFileW.restype = ctypes.c_void_p
    handle = kernel32.CreateFileW(
        str(path),
        GENERIC_READ,
        FILE_SHARE_ALL,
        None,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        None,
    )
    if handle == INVALID_HANDLE_VALUE or handle is None:
        err = ctypes.get_last_error()
        if err == 2:
            raise FileNotFoundError(str(path))
        raise PermissionError(f"CreateFileW failed with WinError {err} for {path}")
    try:
        chunks: list[bytes] = []
        buf = ctypes.create_string_buffer(65536)
        bytes_read = ctypes.c_ulong(0)
        while True:
            ok = kernel32.ReadFile(handle, buf, 65536, ctypes.byref(bytes_read), None)
            if not ok:
                raise OSError(f"ReadFile failed for {path}")
            if bytes_read.value == 0:
                break
            chunks.append(buf.raw[: bytes_read.value])
        return b"".join(chunks)
    finally:
        kernel32.CloseHandle(handle)


def load_vision_cache(cache_path: Path | None = None) -> dict[str, Any]:
    path = (
        cache_path.resolve()
        if cache_path is not None
        else (find_repo_root() / "challenge-artifacts" / "creative_vision_cache.json").resolve()
    )
    with _VISION_CACHE_LOCK:
        cached = _VISION_CACHES.get(path)
        for attempt in range(8):
            try:
                st = path.stat()
                stamp: tuple[int, int] | None = (st.st_mtime_ns, st.st_size)
            except FileNotFoundError:
                if cached is not None and cached[1] and attempt < 3:
                    time.sleep(0.002 * (attempt + 1))
                    continue
                _VISION_CACHES[path] = (None, {})
                return {}
            except OSError:
                if attempt < 7:
                    time.sleep(0.002 * (attempt + 1))
                    continue
                return cached[1] if cached is not None else {}

            if cached is not None and cached[0] == stamp:
                return cached[1]

            try:
                raw_text = _read_bytes_shared(path).decode("utf-8")
                loaded = json.loads(raw_text)
                if isinstance(loaded, dict) and isinstance(loaded.get("assets"), dict):
                    data = loaded["assets"]
                else:
                    data = {}
                _VISION_CACHES[path] = (stamp, data)
                return data
            except (PermissionError, FileNotFoundError, OSError, UnicodeDecodeError, json.JSONDecodeError):
                if attempt < 7:
                    time.sleep(0.002 * (attempt + 1))
                    continue
                if cached is not None:
                    return cached[1]
                _VISION_CACHES[path] = (stamp, {})
                return {}
        return cached[1] if cached is not None else {}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _format_vision_analysis(entry: dict[str, Any], label: str) -> list[str]:
    analysis = entry.get("analysis") or {}
    lines = [f"VLM Visual Inspection ({label}):"]
    if entry.get("duration_seconds") is not None:
        lines.append(f"  Duration: {entry['duration_seconds']}s ({entry.get('dimensions')})")
    if analysis.get("visual_summary"):
        lines.append(f"  Visual summary: {analysis['visual_summary']}")
    if analysis.get("on_screen_text"):
        lines.append(f"  On-screen text: {analysis['on_screen_text']}")
    if analysis.get("text_language"):
        lines.append(f"  On-screen text language: {analysis['text_language']}")
    elements = analysis.get("key_visual_elements") or []
    if elements:
        lines.append("  Key visual elements: " + "; ".join(str(e) for e in elements))
    scenes = analysis.get("scenes") or []
    if scenes:
        lines.append("  Timestamped video scenes (from original video start):")
        for sc in scenes:
            lines.append(f"    [{sc.get('timestamp_range')}] {sc.get('description')}")
    return lines


def _safe_path(dataset_dir: Path, media_path: str) -> Path:
    root = dataset_dir.resolve()
    candidate = (dataset_dir / media_path).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError("media path escapes the supplied dataset directory")
    return candidate


def _to_jpeg_bytes(image: Any) -> bytes:
    from PIL import Image

    frame = image.convert("RGB")
    frame.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    frame.save(output, format="JPEG", quality=88, optimize=True)
    return output.getvalue()


def _image_frame(path: Path) -> tuple[bytes, str]:
    from PIL import Image

    with Image.open(path) as source:
        dimensions = f"{source.width}x{source.height}"
        return _to_jpeg_bytes(source), dimensions


def _video_frame(path: Path, at_seconds: float) -> tuple[bytes, str]:
    import imageio_ffmpeg
    from PIL import Image

    reader = imageio_ffmpeg.read_frames(
        str(path),
        pix_fmt="rgb24",
        input_params=["-ss", f"{max(0.0, at_seconds):.3f}"],
        output_params=["-frames:v", "1"],
    )
    try:
        metadata = next(reader)
        raw = next(reader)
    finally:
        reader.close()
    width, height = metadata["size"]
    frame = Image.frombytes("RGB", (width, height), raw)
    return _to_jpeg_bytes(frame), f"{width}x{height}"


def _frame_targets(
    store: DatasetStore,
    ad_id: str,
    as_of: str,
    duration_seconds: float | None,
    case_scope_ids: set[str] | None = None,
) -> list[tuple[int, str | None]]:
    from datetime import date

    cutoff = date.fromisoformat(as_of)

    def _collect_segments(scope_filter: set[str] | None) -> list[tuple[Any, float]]:
        collected = []
        for delivery_id, rows in store.video_segments_by_delivery.items():
            delivery = store.deliveries_by_id.get(delivery_id)
            if not delivery or delivery.ad_id != ad_id or delivery.delivery_date > cutoff:
                continue
            if scope_filter is not None and delivery.scope_id not in scope_filter:
                continue
            for row in rows:
                if row.reported_on <= cutoff:
                    retention = (
                        row.playbacks_at_end / row.playbacks_at_start
                        if row.playbacks_at_start
                        else 0.0
                    )
                    collected.append((row, retention))
        return collected

    segments = _collect_segments(case_scope_ids)
    if not segments and case_scope_ids is not None:
        segments = _collect_segments(None)

    chosen: list[tuple[int, str | None]] = []
    seen: set[int] = set()
    for row, _ in sorted(
        segments,
        key=lambda item: (
            item[0].playbacks_at_start,
            item[0].cta_clicks or 0,
            item[1],
        ),
        reverse=True,
    ):
        midpoint = (row.segment_start_ms + row.segment_end_ms) // 2
        if midpoint not in seen:
            chosen.append((midpoint, row.segment_report_id))
            seen.add(midpoint)
        if len(chosen) == 3:
            break

    if not chosen:
        if duration_seconds is None or duration_seconds <= 0:
            seconds = [0.0]
        else:
            seconds = sorted(
                {
                    0.0,
                    min(duration_seconds * 0.2, max(0.0, duration_seconds - 0.1)),
                    min(duration_seconds * 0.5, max(0.0, duration_seconds - 0.1)),
                    max(0.0, duration_seconds - 0.5),
                }
            )
        chosen = [(int(second * 1000), None) for second in seconds[:4]]
    return chosen


def inspect_creative_media(
    store: DatasetStore,
    request: RequestRecord,
    ad_id: str,
    include_images: bool = True,
    vision_cache_path: Path | None = None,
) -> dict[str, Any]:
    """Return copy, actual image content, VLM visual analysis, and auditable video frames for an ad."""
    ad = store.ads_by_id.get(ad_id)
    if ad is None:
        return {
            "text": f"Unknown ad ID: {ad_id}",
            "source_ids": [],
            "images": [],
            "frames": [],
        }

    vision_cache = load_vision_cache(vision_cache_path)
    source_ids = [ad_id]
    text_lines = [
        f"Ad ID: {ad.ad_id}",
        f"Brand: {ad.brand}",
        f"Source: {ad.ad_source}",
        f"Copy: {ad.ad_copy or '(none supplied)'}",
        f"Call to action: {ad.cta or '(none supplied)'}",
        f"Media path: {ad.media_path or '(none supplied)'}",
    ]
    images: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    media_paths = [
        item.strip().strip('"').strip("'")
        for item in re.split(r"[\r\n;]+", ad.media_path or "")
        if item.strip()
    ]
    if not media_paths:
        text_lines.append("No local media path is recorded for this ad.")
    elif len(media_paths) > 1:
        text_lines.append(f"Carousel/multi-asset creative with {len(media_paths)} media items in order.")
    resolved_paths = []
    for raw_path in media_paths:
        try:
            resolved_paths.append((raw_path, _safe_path(store.dataset_dir, raw_path)))
        except ValueError as exc:
            text_lines.append(f"Rejected media path {raw_path}: {exc}")

    video_paths = [
        path for _, path in resolved_paths if path.suffix.lower() == ".mp4"
    ]
    for index, (raw_path, path) in enumerate(resolved_paths, start=1):
        if not path.is_file():
            text_lines.append(f"Recorded local media file is missing: {raw_path}")
            continue
        suffix = path.suffix.lower()
        cached_entry = vision_cache.get(raw_path)
        if cached_entry and cached_entry.get("sha256") != _file_sha256(path):
            cached_entry = None

        if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
            reference = (
                "full image"
                if len(resolved_paths) == 1
                else f"carousel image {index} of {len(resolved_paths)}"
            )
            if not include_images and cached_entry:
                frames.append(
                    {
                        "reference": reference,
                        "media_path": raw_path,
                        "dimensions": cached_entry.get("dimensions", ""),
                        "sha256": cached_entry["sha256"],
                    }
                )
                text_lines.append(
                    f"Opened local {reference} ({cached_entry.get('dimensions')}) from {raw_path}."
                )
                text_lines.extend(_format_vision_analysis(cached_entry, reference))
                continue
            try:
                payload, dimensions = _image_frame(path)
                digest = hashlib.sha256(payload).hexdigest()
                if include_images:
                    images.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": base64.b64encode(payload).decode("ascii"),
                            },
                        }
                    )
                frames.append(
                    {
                        "reference": reference,
                        "media_path": raw_path,
                        "dimensions": dimensions,
                        "sha256": digest,
                    }
                )
                text_lines.append(
                    f"Opened local {reference} ({dimensions}) from {raw_path}."
                )
                if cached_entry:
                    text_lines.extend(_format_vision_analysis(cached_entry, reference))
            except Exception as exc:
                text_lines.append(
                    f"Local image {raw_path} could not be decoded: "
                    f"{type(exc).__name__}: {exc}"
                )
            continue

        if suffix != ".mp4":
            text_lines.append(
                f"Unsupported local media type for {raw_path}: {suffix or '(no extension)'}."
            )
            continue

        if not include_images and cached_entry:
            case_sids = {s.scope_id for s in store.scopes_by_case.get(request.case_id, [])}
            targets = _frame_targets(
                store,
                ad_id,
                request.as_of.isoformat(),
                cached_entry.get("duration_seconds"),
                case_scope_ids=case_sids,
            )
            for millis, segment_id in targets:
                reference = f"original video at {format_ms_range(millis, millis)}"
                frames.append(
                    {
                        "reference": reference,
                        "media_path": raw_path,
                        "dimensions": cached_entry.get("dimensions", ""),
                        "sha256": cached_entry["sha256"],
                        "segment_report_id": segment_id,
                    }
                )
                if segment_id:
                    source_ids.append(segment_id)
                    segment = next(
                        (
                            item
                            for rows in store.video_segments_by_delivery.values()
                            for item in rows
                            if item.segment_report_id == segment_id
                        ),
                        None,
                    )
                    if segment:
                        text_lines.append(
                            f"Engagement window {segment.segment_report_id}: "
                            f"{format_ms_range(segment.segment_start_ms, segment.segment_end_ms)}; "
                            f"{segment.playbacks_at_end}/{segment.playbacks_at_start} "
                            "viewers remained at the end; "
                            f"CTA clicks={segment.cta_clicks}."
                        )
            text_lines.extend(_format_vision_analysis(cached_entry, raw_path))
            continue

        try:
            import imageio_ffmpeg

            if path.stat().st_size == 0:
                raise OSError(f"Video file is empty: {raw_path}")
            probe = subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            if "Video:" not in (probe.stderr or ""):
                raise OSError(f"Could not load video metadata for {raw_path}")

            metadata = imageio_ffmpeg.read_frames(
                str(path), pix_fmt="rgb24"
            )
            try:
                info = next(metadata)
            finally:
                metadata.close()
            duration = float(info.get("duration") or 0.0) or None
            if len(video_paths) == 1:
                case_sids = {s.scope_id for s in store.scopes_by_case.get(request.case_id, [])}
                targets = _frame_targets(
                    store,
                    ad_id,
                    request.as_of.isoformat(),
                    duration,
                    case_scope_ids=case_sids,
                )
            else:
                targets = [(0, None)]
                if duration and duration > 4:
                    targets.append((min(3000, int((duration - 0.1) * 1000)), None))
            for millis, segment_id in targets:
                try:
                    payload, dimensions = _video_frame(path, millis / 1000.0)
                except (StopIteration, RuntimeError):
                    continue
                digest = hashlib.sha256(payload).hexdigest()
                if include_images:
                    images.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": base64.b64encode(payload).decode("ascii"),
                            },
                        }
                    )
                reference = f"original video at {format_ms_range(millis, millis)}"
                frames.append(
                    {
                        "reference": reference,
                        "media_path": raw_path,
                        "dimensions": dimensions,
                        "sha256": digest,
                        "segment_report_id": segment_id,
                    }
                )
                if segment_id:
                    source_ids.append(segment_id)
                    segment = next(
                        (
                            item
                            for rows in store.video_segments_by_delivery.values()
                            for item in rows
                            if item.segment_report_id == segment_id
                        ),
                        None,
                    )
                    if segment:
                        text_lines.append(
                            f"Engagement window {segment.segment_report_id}: "
                            f"{format_ms_range(segment.segment_start_ms, segment.segment_end_ms)}; "
                            f"{segment.playbacks_at_end}/{segment.playbacks_at_start} "
                            "viewers remained at the end; "
                            f"CTA clicks={segment.cta_clicks}."
                        )
                text_lines.append(
                    f"Opened local video frame at {reference} from {raw_path} ({dimensions})."
                )
            if cached_entry:
                text_lines.extend(_format_vision_analysis(cached_entry, raw_path))
        except Exception as exc:
            text_lines.append(
                f"Local video {raw_path} could not be decoded: "
                f"{type(exc).__name__}: {exc}"
            )

    if resolved_paths and not images and not frames:
        text_lines.append("No decodable image or video frames were found.")

    return {
        "text": "\n".join(text_lines),
        "source_ids": sorted(set(source_ids)),
        "images": images,
        "frames": frames,
    }
