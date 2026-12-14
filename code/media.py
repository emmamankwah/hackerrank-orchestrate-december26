"""Local creative inspection for campaign images and video frames."""

from __future__ import annotations

import base64
import hashlib
import io
import re
from pathlib import Path
from typing import Any

from evidence import format_ms_range
from loaders import DatasetStore
from schemas import RequestRecord


MAX_IMAGE_EDGE = 1280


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
    store: DatasetStore, ad_id: str, as_of: str, duration_seconds: float | None
) -> list[tuple[int, str | None]]:
    from datetime import date

    cutoff = date.fromisoformat(as_of)
    segments = []
    for delivery_id, rows in store.video_segments_by_delivery.items():
        delivery = store.deliveries_by_id.get(delivery_id)
        if not delivery or delivery.ad_id != ad_id or delivery.delivery_date > cutoff:
            continue
        for row in rows:
            if row.reported_on <= cutoff:
                # Prefer segments with more observed starts, then stronger retention.
                retention = (
                    row.playbacks_at_end / row.playbacks_at_start
                    if row.playbacks_at_start
                    else 0.0
                )
                segments.append((row, retention))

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
    store: DatasetStore, request: RequestRecord, ad_id: str
) -> dict[str, Any]:
    """Return copy, actual image content, and auditable video frames for an ad."""
    ad = store.ads_by_id.get(ad_id)
    if ad is None:
        return {
            "text": f"Unknown ad ID: {ad_id}",
            "source_ids": [],
            "images": [],
            "frames": [],
        }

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
        if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
            try:
                payload, dimensions = _image_frame(path)
                digest = hashlib.sha256(payload).hexdigest()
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
                reference = (
                    "full image"
                    if len(resolved_paths) == 1
                    else f"carousel image {index}"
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

        try:
            import imageio_ffmpeg

            metadata = imageio_ffmpeg.read_frames(
                str(path), pix_fmt="rgb24"
            )
            try:
                info = next(metadata)
            finally:
                metadata.close()
            duration = float(info.get("duration") or 0.0) or None
            if len(video_paths) == 1:
                targets = _frame_targets(
                    store, ad_id, request.as_of.isoformat(), duration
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
        except Exception as exc:
            text_lines.append(
                f"Local video {raw_path} could not be decoded: "
                f"{type(exc).__name__}: {exc}"
            )

    if resolved_paths and not images:
        text_lines.append("No decodable image or video frames were found.")

    return {
        "text": "\n".join(text_lines),
        "source_ids": sorted(set(source_ids)),
        "images": images,
        "frames": frames,
    }
