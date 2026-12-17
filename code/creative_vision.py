"""Build a SHA-256-keyed multimodal VLM creative inspection catalog for local media assets."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from evidence import format_ms_range
from loaders import DEFAULT_DATASET_DIR, DatasetStore, find_repo_root


ROOT = find_repo_root()
DEFAULT_CACHE_PATH = ROOT / "challenge-artifacts" / "creative_vision_cache.json"
SUPPORTED_MEDIA_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".mp4"}


def _detect_codex_model() -> str:
    cfg = Path.home() / ".codex" / "config.toml"
    if cfg.is_file():
        for line in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.match(r'^\s*model\s*=\s*"([^"]+)"', line)
            if m:
                return m.group(1)
    return "gpt-6-luna"


def _redact_secrets(text: str) -> str:
    redacted = text
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY"):
        val = os.environ.get(var)
        if val:
            redacted = redacted.replace(val, "[redacted]")
    return redacted

IMAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "visual_summary": {"type": "string"},
        "on_screen_text": {"type": "string"},
        "text_language": {"type": "string"},
        "key_visual_elements": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "visual_summary",
        "on_screen_text",
        "text_language",
        "key_visual_elements",
    ],
    "additionalProperties": False,
}

VIDEO_SCHEMA = {
    "type": "object",
    "properties": {
        "visual_summary": {"type": "string"},
        "on_screen_text": {"type": "string"},
        "text_language": {"type": "string"},
        "key_visual_elements": {"type": "array", "items": {"type": "string"}},
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp_range": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["timestamp_range", "description"],
                "additionalProperties": False,
            },
        },
    },
    "required": [
        "visual_summary",
        "on_screen_text",
        "text_language",
        "key_visual_elements",
        "scenes",
    ],
    "additionalProperties": False,
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _extract_video_frame(path: Path, at_seconds: float) -> Image.Image:
    import imageio_ffmpeg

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
    return Image.frombytes("RGB", (width, height), raw)


def _safe_nonneg_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value if value >= 0 else 0
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
    return 0


_REPLACE_LOCKS_GUARD = threading.Lock()
_REPLACE_LOCKS: dict[str, threading.Lock] = {}


def _replace_lock_for(dst: Path) -> threading.Lock:
    key = os.path.normcase(os.path.abspath(str(dst)))
    with _REPLACE_LOCKS_GUARD:
        lock = _REPLACE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _REPLACE_LOCKS[key] = lock
        return lock


def _atomic_replace(src: Path, dst: Path, attempts: int = 60) -> None:
    last_exc: Exception | None = None
    with _replace_lock_for(dst):
        for attempt in range(attempts):
            try:
                os.replace(src, dst)
                return
            except PermissionError as exc:
                last_exc = exc
                delay = min(0.05, 0.002 * (attempt + 1) + random.uniform(0.0, 0.005))
                time.sleep(delay)
    if last_exc is not None:
        raise last_exc


def _video_duration_and_size(path: Path) -> tuple[float, tuple[int, int]]:
    import imageio_ffmpeg

    if path.stat().st_size == 0:
        raise OSError(f"Video file is empty: {path}")
    probe = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    stderr_txt = probe.stderr or ""
    if "Video:" not in stderr_txt:
        raise OSError(f"Could not load video metadata from {path}")

    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        info = next(reader)
    finally:
        reader.close()
    duration = float(info.get("duration") or 0.0)
    size = tuple(info.get("size") or (360, 360))
    return duration, (int(size[0]), int(size[1]))


def _sample_timestamps_ms(
    duration_s: float, segment_ranges_ms: list[tuple[int, int]]
) -> list[int]:
    dur_ms = max(1000, int(duration_s * 1000))
    targets: set[int] = {0, max(0, dur_ms - 400)}

    # Include midpoints and starts of all recorded video segment windows
    for start_ms, end_ms in segment_ranges_ms:
        mid = (start_ms + end_ms) // 2
        targets.add(min(max(0, start_ms), max(0, dur_ms - 200)))
        targets.add(min(max(0, mid), max(0, dur_ms - 200)))

    # Add evenly spaced timeline frames so we get up to 12 rich frames across the full video
    n_grid = 8 if duration_s <= 12 else (10 if duration_s <= 25 else 12)
    for i in range(n_grid):
        t = int(round((dur_ms - 300) * i / max(1, n_grid - 1)))
        targets.add(max(0, t))

    sorted_ts = sorted(targets)
    # Deduplicate frames closer than 600ms unless <= 12 frames total
    if len(sorted_ts) > 12:
        deduped: list[int] = []
        min_gap = max(700, dur_ms // 13)
        for ts in sorted_ts:
            if not deduped or ts - deduped[-1] >= min_gap:
                deduped.append(ts)
        if deduped[-1] < sorted_ts[-1] - 400 and len(deduped) < 12:
            deduped.append(sorted_ts[-1])
        sorted_ts = deduped[:12]
    return sorted_ts


def _make_contact_sheet(
    video_path: Path, timestamps_ms: list[int], out_path: Path
) -> list[dict[str, Any]]:
    frames: list[tuple[int, Image.Image]] = []
    for ts_ms in timestamps_ms:
        try:
            img = _extract_video_frame(video_path, ts_ms / 1000.0)
            frames.append((ts_ms, img))
        except (StopIteration, RuntimeError):
            continue
    if not frames:
        raise RuntimeError(f"Could not extract any frames from {video_path}")

    cell_w = min(360, frames[0][1].width)
    scale = cell_w / max(1, frames[0][1].width)
    cell_h = max(120, int(round(frames[0][1].height * scale)))
    header_h = 28
    cols = min(4, len(frames))
    rows = math.ceil(len(frames) / cols)

    sheet = Image.new("RGB", (cols * cell_w, rows * (cell_h + header_h)), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    frame_meta: list[dict[str, Any]] = []
    for idx, (ts_ms, img) in enumerate(frames):
        r = idx // cols
        c = idx % cols
        x = c * cell_w
        y = r * (cell_h + header_h)
        resized = img.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        sheet.paste(resized, (x, y + header_h))
        label = format_ms_range(ts_ms, ts_ms).split("-")[0]
        draw.rectangle([x, y, x + cell_w, y + header_h], fill=(24, 24, 28))
        draw.text((x + 8, y + 4), f"Frame {idx + 1} | {label}", fill=(255, 255, 120), font=font)
        frame_meta.append({"index": idx + 1, "timestamp_ms": ts_ms, "timestamp": label})

    sheet.save(out_path, format="JPEG", quality=90, optimize=True)
    return frame_meta


def _find_codex_exe() -> str:
    exe = shutil.which("codex.cmd") or shutil.which("codex")
    if not exe:
        raise RuntimeError("codex CLI not found in PATH")
    return exe


def _run_codex_vision(
    image_path: Path,
    prompt: str,
    schema_path: Path,
    clean_cwd: Path,
    reasoning_effort: str = "low",
    model: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cmd = [
        _find_codex_exe(),
        "exec",
        "--ephemeral",
        "--json",
        "--skip-git-repo-check",
        "-s",
        "read-only",
        "-C",
        str(clean_cwd),
        "-c",
        f'model_reasoning_effort="{reasoning_effort}"',
        "--output-schema",
        str(schema_path),
        "-i",
        str(image_path),
    ]
    if model:
        cmd.extend(["-m", model])
    cmd.append("-")

    proc = None
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=120,
            )
            if proc.returncode == 0:
                break
            err_detail = _redact_secrets((proc.stderr or "")[:400])
            last_exc = RuntimeError(
                f"codex vision failed rc={proc.returncode}: {err_detail}"
            )
        except subprocess.TimeoutExpired:
            last_exc = RuntimeError("codex vision timed out after 120s")
        if attempt < 2:
            time.sleep(2 * (attempt + 1))

    if proc is None or proc.returncode != 0:
        raise last_exc or RuntimeError("codex vision failed")

    final_text = ""
    usage = {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
    }
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "item.completed":
            item = event.get("item") or {}
            if item.get("type") == "agent_message" and item.get("text"):
                final_text = str(item["text"])
        elif event.get("type") == "turn.completed":
            raw_usage = event.get("usage")
            if isinstance(raw_usage, dict):
                usage["input_tokens"] += _safe_nonneg_int(raw_usage.get("input_tokens"))
                usage["cached_input_tokens"] += _safe_nonneg_int(raw_usage.get("cached_input_tokens"))
                usage["output_tokens"] += _safe_nonneg_int(raw_usage.get("output_tokens"))

    if not final_text:
        raise RuntimeError(
            f"codex vision returned no agent_message: {_redact_secrets((proc.stdout or '')[:300])}"
        )
    parsed = json.loads(final_text)
    return parsed, usage


def _collect_media_tasks(store: DatasetStore) -> list[dict[str, Any]]:
    media_ads: dict[str, list[str]] = {}
    media_brands: dict[str, set[str]] = {}
    media_segments: dict[str, list[tuple[int, int]]] = {}

    for ad in store.ads_by_id.values():
        paths = [
            p.strip().strip('"').strip("'")
            for p in re.split(r"[\r\n;]+", ad.media_path or "")
            if p.strip()
        ]
        for p in paths:
            media_ads.setdefault(p, []).append(ad.ad_id)
            media_brands.setdefault(p, set()).add(ad.brand)

    for did, segs in store.video_segments_by_delivery.items():
        d = store.deliveries_by_id.get(did)
        if not d:
            continue
        ad = store.ads_by_id.get(d.ad_id)
        if not ad:
            continue
        for p in re.split(r"[\r\n;]+", ad.media_path or ""):
            p = p.strip().strip('"').strip("'")
            if p.lower().endswith(".mp4"):
                for s in segs:
                    media_segments.setdefault(p, []).append(
                        (s.segment_start_ms, s.segment_end_ms)
                    )

    tasks = []
    root = store.dataset_dir.resolve()
    for rel_path in sorted(media_ads):
        candidate = (store.dataset_dir / rel_path).resolve()
        if candidate != root and root not in candidate.parents:
            continue
        if not candidate.is_file():
            continue
        if candidate.suffix.lower() not in SUPPORTED_MEDIA_EXTENSIONS:
            continue
        tasks.append(
            {
                "media_path": rel_path,
                "full_path": candidate,
                "sha256": file_sha256(candidate),
                "is_video": candidate.suffix.lower() == ".mp4",
                "brands": sorted(media_brands.get(rel_path, set())),
                "ad_ids": sorted(set(media_ads[rel_path])),
                "segment_ranges_ms": sorted(set(media_segments.get(rel_path, []))),
            }
        )
    return tasks


def inspect_single_media(
    task: dict[str, Any],
    img_schema_path: Path,
    vid_schema_path: Path,
    clean_cwd: Path,
    tmp_dir: Path,
    model: str | None = None,
) -> dict[str, Any]:
    rel_path = task["media_path"]
    full_path: Path = task["full_path"]
    brands_str = ", ".join(task["brands"])

    if not task["is_video"]:
        with Image.open(full_path) as im:
            dims = f"{im.width}x{im.height}"
        prompt = (
            f"Inspect this marketing ad image for brand(s): {brands_str} (file: {rel_path}). "
            "Be strictly factual and thorough. Report:\n"
            "1. visual_summary: exact products shown (e.g. Watch vs AirPods vs phone case color/camera cutout, "
            "single cup vs two cups, matcha vs oolong, presenter/signage, UI screens/charts/tables, people/hands, framing).\n"
            "2. on_screen_text: ALL verbatim readable text visible inside the image (headlines, captions, labels, UI labels, disclaimers, buttons).\n"
            "3. text_language: ISO language code of the on-screen text (e.g., en, es, fr, hi, te, or none).\n"
            "4. key_visual_elements: concise list of concrete visual details that could matter for ad placement approval or A/B creative testing."
        )
        analysis, usage = _run_codex_vision(
            full_path, prompt, img_schema_path, clean_cwd, model=model
        )
        return {
            "media_path": rel_path,
            "sha256": task["sha256"],
            "media_type": "image",
            "dimensions": dims,
            "ad_ids": task["ad_ids"],
            "analysis": analysis,
            "usage": usage,
        }

    duration_s, (w, h) = _video_duration_and_size(full_path)
    timestamps_ms = _sample_timestamps_ms(duration_s, task["segment_ranges_ms"])
    rel_digest = hashlib.sha256(rel_path.encode("utf-8")).hexdigest()[:16]
    sheet_path = tmp_dir / f"{rel_digest}_{task['sha256'][:8]}_sheet.jpg"
    frame_meta = _make_contact_sheet(full_path, timestamps_ms, sheet_path)
    seg_note = ""
    if task["segment_ranges_ms"]:
        ranges_txt = ", ".join(
            format_ms_range(s, e) for s, e in task["segment_ranges_ms"]
        )
        seg_note = f" Pay special attention to recorded engagement windows: {ranges_txt}."

    prompt = (
        f"Inspect this timestamped storyboard contact sheet of a {duration_s:.1f}-second marketing video ad "
        f"for brand(s): {brands_str} (file: {rel_path}). Each tile has its exact timestamp from the start of the video "
        f"in the yellow top bar.{seg_note} Be strictly factual and thorough. Report:\n"
        "1. visual_summary: what opens the video, what happens mid-video (product demo, UI screen, pickup selector, presenter, signage), and how it ends.\n"
        "2. on_screen_text: ALL verbatim readable on-screen text, titles, UI lines, offers, and CTA lines across frames.\n"
        "3. text_language: ISO language code of on-screen text (e.g., en, es, fr, hi, or none).\n"
        "4. key_visual_elements: concise list of concrete visual elements, screens, props, signs, or scenes.\n"
        "5. scenes: chronological timestamped scene list using MM:SS-MM:SS ranges describing exact visuals and on-screen text at each stage."
    )
    analysis, usage = _run_codex_vision(
        sheet_path, prompt, vid_schema_path, clean_cwd, model=model
    )
    return {
        "media_path": rel_path,
        "sha256": task["sha256"],
        "media_type": "video",
        "duration_seconds": round(duration_s, 2),
        "dimensions": f"{w}x{h}",
        "sampled_frames": frame_meta,
        "ad_ids": task["ad_ids"],
        "analysis": analysis,
        "usage": usage,
    }


def build_vision_cache(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    cache_path: Path = DEFAULT_CACHE_PATH,
    workers: int = 8,
    model: str | None = None,
) -> dict[str, Any]:
    store = DatasetStore(dataset_dir)
    tasks = _collect_media_tasks(store)

    resolved_model = model or _detect_codex_model()
    existing: dict[str, Any] = {
        "model": resolved_model,
        "provider": "codex-cli",
        "assets": {},
        "usage": {"calls": 0, "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0},
    }
    if cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("assets"), dict):
                existing = loaded
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            pass

    assets: dict[str, Any] = existing.get("assets", {})
    pending = [
        t for t in tasks
        if t["media_path"] not in assets
        or assets[t["media_path"]].get("sha256") != t["sha256"]
    ]
    print(
        f"Vision catalog: {len(tasks)} total unique media files, "
        f"{len(tasks) - len(pending)} cached, {len(pending)} to inspect.",
        flush=True,
    )
    if not pending:
        return existing

    lock = threading.Lock()
    tmp_root = Path(tempfile.mkdtemp(prefix="creative-vision-"))
    clean_cwd = tmp_root / "cwd"
    clean_cwd.mkdir(parents=True, exist_ok=True)
    img_schema_path = tmp_root / "image_schema.json"
    vid_schema_path = tmp_root / "video_schema.json"
    img_schema_path.write_text(json.dumps(IMAGE_SCHEMA), encoding="utf-8")
    vid_schema_path.write_text(json.dumps(VIDEO_SCHEMA), encoding="utf-8")

    def _save() -> None:
        total_calls = len(assets)
        total_in = sum(_safe_nonneg_int((a.get("usage") or {}).get("input_tokens")) for a in assets.values())
        total_cached = sum(_safe_nonneg_int((a.get("usage") or {}).get("cached_input_tokens")) for a in assets.values())
        total_out = sum(_safe_nonneg_int((a.get("usage") or {}).get("output_tokens")) for a in assets.values())
        payload = {
            "provider": "codex-cli",
            "model": resolved_model,
            "usage": {
                "calls": total_calls,
                "input_tokens": total_in,
                "cached_input_tokens": total_cached,
                "output_tokens": total_out,
            },
            "assets": dict(sorted(assets.items())),
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=cache_path.parent,
                prefix=".vision_cache_",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            _atomic_replace(tmp_path, cache_path)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    done = 0
    errors: list[tuple[str, str]] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            future_map = {
                ex.submit(
                    inspect_single_media,
                    t,
                    img_schema_path,
                    vid_schema_path,
                    clean_cwd,
                    tmp_root,
                    model,
                ): t
                for t in pending
            }
            for fut in concurrent.futures.as_completed(future_map):
                t = future_map[fut]
                try:
                    result = fut.result()
                    with lock:
                        assets[t["media_path"]] = result
                        done += 1
                        if done % 8 == 0 or done == len(pending):
                            _save()
                        print(
                            f"[{done}/{len(pending)}] {t['media_path']} "
                            f"({result['media_type']}, lang={result['analysis'].get('text_language')})",
                            flush=True,
                        )
                except Exception as exc:
                    with lock:
                        errors.append((t["media_path"], f"{type(exc).__name__}: {exc}"))
                        print(f"[ERR] {t['media_path']}: {exc}", file=sys.stderr, flush=True)
        with lock:
            _save()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    if errors:
        raise RuntimeError(f"{len(errors)} media assets failed inspection: {errors[:5]}")
    return json.loads(cache_path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect all unique media assets with VLM.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    data = build_vision_cache(args.dataset.resolve(), args.cache.resolve(), args.workers, args.model)
    print("Completed vision catalog:", data["usage"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
