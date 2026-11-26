"""Pinned, resumable VisDrone and inert C05 checkpoint preparation.

External model objects are interpreted as data only; no serialized callable runs.
The dataset ZIPs are read in place after bounded member validation, never extracted.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import stat
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import torch
from PIL import Image

try:
    from .static_checkpoint import inventory, parse
except ImportError:
    from static_checkpoint import inventory, parse

SOURCES = {
    "checkpoint": {
        "filename": "baseline_sparse_4-2.pt",
        "url": "https://media.githubusercontent.com/media/Lfan-ke/yolomoe-ln/5344b8b64d35c0045462353811b507b571eb1594/results/weights/baseline_sparse_4-2.pt",
        "sha256": "8879139f585ffdfe7330cb6f9379d2d05403f983950b5b2c159b217421ed3302",
        "bytes": 6143933,
        "note": "Contributor artifact, not an official Tencent checkpoint; downloaded from publisher, not redistributed.",
    },
    "train": {
        "filename": "VisDrone2019-DET-train.zip",
        "url": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip",
        "sha256": "86a77eba93137bfc16e4993860de9245b0675c0dba0d3ab98fb458699e256f84",
        "bytes": 1549875511,
    },
    "val": {
        "filename": "VisDrone2019-DET-val.zip",
        "url": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip",
        "sha256": "abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9",
        "bytes": 81638851,
    },
}
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
SIZE = 640
SCHEMA_VERSION = 1


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def verify_source(path: Path, source: dict) -> bool:
    return path.is_file() and path.stat().st_size == source["bytes"] and sha256(path) == source["sha256"]


def download(source: dict, directory: Path, emit, local_source: Path | None = None) -> Path:
    """Resume HTTP ranges, enforce size and digest, and publish only complete files."""
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / source["filename"]
    if verify_source(destination, source):
        emit("DATA", f"Verified cached {destination.name}", bytes=source["bytes"])
        return destination
    if destination.exists():
        raise ValueError(f"Existing source has wrong size/SHA256: {destination}; preserve it for inspection")
    partial = destination.with_suffix(destination.suffix + ".part")
    if local_source is not None:
        candidates = [p for p in local_source.rglob(source["filename"]) if p.resolve() != destination.resolve()]
        matching = next((p for p in candidates if verify_source(p, source)), None)
        if matching is None:
            raise FileNotFoundError(f"No verified {source['filename']} below local source {local_source}")
        shutil.copyfile(matching, partial)
    else:
        for attempt in range(6):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                if offset > source["bytes"]:
                    raise ValueError(f"Oversized partial download: {partial}")
                if offset == source["bytes"]:
                    if verify_source(partial, source):
                        break
                    partial.unlink()
                    offset = 0
                headers = {"User-Agent": "YOLO-Master-research/1.0", "Accept-Encoding": "identity"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                request = urllib.request.Request(source["url"], headers=headers)
                emit(
                    "DOWNLOAD",
                    f"Fetching {destination.name}",
                    received=offset,
                    total=source["bytes"],
                    attempt=attempt + 1,
                )
                with urllib.request.urlopen(request, timeout=60) as response:
                    if not response.geturl().startswith("https://"):
                        raise ValueError("Download redirected outside HTTPS")
                    if offset and response.status == 206:
                        expected = f"bytes {offset}-"
                        if not response.headers.get("Content-Range", "").startswith(expected):
                            raise ValueError("Server returned an invalid resume range")
                    elif response.status == 200:
                        offset = 0
                    else:
                        raise ValueError(f"Unexpected HTTP status {response.status}")
                    last_emit = time.monotonic()
                    with partial.open("ab" if offset else "wb") as handle:
                        while block := response.read(1024**2):
                            offset += len(block)
                            if offset > source["bytes"]:
                                raise ValueError("Download exceeded pinned byte count")
                            handle.write(block)
                            if time.monotonic() - last_emit >= 10:
                                emit(
                                    "DOWNLOAD",
                                    destination.name,
                                    received=offset,
                                    total=source["bytes"],
                                    percent=round(100 * offset / source["bytes"], 1),
                                )
                                last_emit = time.monotonic()
                        handle.flush()
                        os.fsync(handle.fileno())
                if verify_source(partial, source):
                    break
                if partial.stat().st_size == source["bytes"]:
                    partial.unlink()
                raise ValueError("Download incomplete or SHA256 mismatch")
            except (OSError, urllib.error.URLError, ValueError) as error:
                emit("RETRY", f"{destination.name}: {type(error).__name__}: {error}", attempt=attempt + 1)
                if attempt == 5:
                    raise RuntimeError(f"Could not download and verify {destination.name}") from error
                time.sleep(min(2**attempt, 10))
    if not verify_source(partial, source):
        raise ValueError(f"Pinned source integrity failed: {partial}")
    partial.replace(destination)
    emit("DATA", f"Download verified: {destination.name}", sha256=source["sha256"])
    return destination


def validate_archive(archive: zipfile.ZipFile, split: str) -> list[str]:
    """Reject traversal, special files, duplicates and oversized ZIP members."""
    prefix = f"VisDrone2019-DET-{split}"
    entries = archive.infolist()
    if len(entries) > 14000 or sum(item.file_size for item in entries) > 2 * 1024**3:
        raise ValueError("Dataset ZIP exceeds bounded inventory")
    if len({item.filename for item in entries}) != len(entries):
        raise ValueError("Duplicate ZIP member")
    for item in entries:
        path = PurePosixPath(item.filename)
        mode = item.external_attr >> 16
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in item.filename
            or not path.parts
            or path.parts[0] != prefix
        ):
            raise ValueError(f"Unsafe ZIP member: {item.filename}")
        kind = stat.S_IFMT(mode)
        if kind not in (0, stat.S_IFREG, stat.S_IFDIR) or item.flag_bits & 1:
            raise ValueError(f"Special/encrypted ZIP member: {item.filename}")
        if item.file_size > 64 * 1024**2:
            raise ValueError(f"Oversized ZIP member: {item.filename}")
        if not item.is_dir() and not (
            len(path.parts) == 3
            and path.parts[1] in ("images", "annotations")
            and path.suffix == (".jpg" if path.parts[1] == "images" else ".txt")
            or item.filename == f"{prefix}/.DS_Store"
        ):
            raise ValueError(f"Unexpected ZIP member: {item.filename}")
    images = sorted(
        item.filename
        for item in entries
        if item.filename.startswith(prefix + "/images/") and item.filename.endswith(".jpg")
    )
    annotations = {
        PurePosixPath(item.filename).stem
        for item in entries
        if item.filename.startswith(prefix + "/annotations/") and item.filename.endswith(".txt")
    }
    if {PurePosixPath(name).stem for name in images} != annotations:
        raise ValueError("Unpaired images and annotations")
    return images


def canonical_state_hash(state: dict) -> str:
    """Stable across torch.save container metadata and checkpoint filenames."""
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def convert_checkpoint(source: Path, destination: Path) -> dict:
    """Read primitive storage bytes from an inert protocol-2 pickle inventory."""
    if not verify_source(source, SOURCES["checkpoint"]):
        raise ValueError("Unrecognized source checkpoint; refusing conversion")
    state = {}
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        if len(entries) > 10000 or sum(item.file_size for item in entries) > 128 * 1024**2:
            raise ValueError("Checkpoint ZIP exceeds inspection limits")
        if len({item.filename for item in entries}) != len(entries):
            raise ValueError("Duplicate checkpoint members")
        names = [item.filename for item in entries if item.filename.endswith("/data.pkl")]
        if len(names) != 1 or archive.getinfo(names[0]).file_size > 8 * 1024**2:
            raise ValueError("Invalid checkpoint pickle size/count")
        prefix = names[0].rsplit("/", 1)[0]
        if archive.read(prefix + "/byteorder") != b"little":
            raise ValueError("Unsupported checkpoint byte order")
        root = parse(archive.read(names[0]))
        metadata = inventory(root["model"])["tensors"]
        formats = {
            "torch HalfStorage": (torch.float16, 2),
            "torch FloatStorage": (torch.float32, 4),
            "torch LongStorage": (torch.int64, 8),
        }
        for name, entry in metadata.items():
            if not entry["persistent"]:
                continue
            key = entry["storage_key"]
            if not isinstance(key, str) or not key.isdigit():
                raise ValueError("Invalid numeric storage key")
            if (
                entry["storage_offset"] != 0
                or entry["numel"] != entry["storage_numel"]
                or any(d < 0 for d in entry["shape"])
            ):
                raise ValueError(f"Unsupported strided storage: {name}")
            dtype, width = formats[entry["storage_type"]]
            raw = bytearray(archive.read(prefix + "/data/" + key))
            if len(raw) != entry["storage_numel"] * width:
                raise ValueError(f"Wrong storage byte count: {name}")
            tensor = torch.frombuffer(raw, dtype=dtype).reshape(entry["shape"]).clone()
            if list(tensor.stride()) != entry["stride"] or not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"Invalid tensor storage: {name}")
            state[name] = tensor
    if len(state) != 840:
        raise ValueError(f"Unexpected persistent state size: {len(state)}")
    digest = canonical_state_hash(state)
    if digest != "2d64714bd3caa94b3e4224a24b4d942d9a2df107e7b650edab60900f1e020e18":
        raise ValueError("C05 canonical tensor state differs from the audited reference")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        current = torch.load(destination, map_location="cpu", weights_only=True)
        if canonical_state_hash(current) != digest:
            raise ValueError(f"Converted state differs from pinned source: {destination}")
    else:
        temporary = destination.with_suffix(".tmp")
        torch.save(state, temporary)
        restored = torch.load(temporary, map_location="cpu", weights_only=True)
        if canonical_state_hash(restored) != digest or torch.serialization.get_unsafe_globals_in_checkpoint(temporary):
            raise ValueError("Tensor-only round trip failed")
        temporary.replace(destination)
    return {
        "entries": len(state),
        "canonical_state_sha256": digest,
        "file_sha256": sha256(destination),
        "conversion": "inert numeric storage extraction; no serialized callable executed",
    }


def annotations(raw: bytes, width: int, height: int, validation: bool) -> tuple[np.ndarray, list, list]:
    kept, excluded, edits = [], [], []
    for number, text in enumerate(raw.decode("utf-8").splitlines(), 1):
        values = [int(value) for value in text.strip().rstrip(",").split(",")]
        if len(values) != 8:
            raise ValueError(f"Wrong annotation field count at line {number}")
        x, y, w, h, score, cls, truncation, occlusion = values
        if score not in (0, 1) or cls not in range(12) or truncation not in (0, 1, 2) or occlusion not in (0, 1, 2):
            raise ValueError(f"Invalid annotation attributes at line {number}")
        if score == 0 or cls not in range(1, 11):
            excluded.append({"line": number, "values": values, "reason": "ignored_region_or_class"})
            continue
        x1, y1, x2, y2 = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
        if validation and (w <= 0 or h <= 0 or [x1, y1, x2 - x1, y2 - y1] != [x, y, w, h]):
            raise ValueError("Validation annotations violate frozen conversion")
        if x2 <= x1 or y2 <= y1:
            edit = {"line": number, "values": values, "action": "exclude_zero_area_after_clip"}
            edits.append(edit)
            excluded.append(edit)
            continue
        if [x1, y1, x2 - x1, y2 - y1] != [x, y, w, h]:
            edits.append({"line": number, "values": values, "action": "clip", "clipped": [x1, y1, x2, y2]})
        if validation:
            normalized = ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
            kept.append([cls - 1, *[float(f"{value:.9f}") for value in normalized]])
        else:
            kept.append([cls - 1, x1, y1, x2, y2])
    labels = np.asarray(kept, dtype=np.float32).reshape(-1, 5)
    if validation:
        dims = np.asarray([width, height], dtype=np.float32)
        xy, wh = labels[:, 1:3], labels[:, 3:5]
        labels = np.concatenate((labels[:, :1], (xy - wh / 2) * dims, (xy + wh / 2) * dims), axis=1)
    if not np.isfinite(labels).all():
        raise ValueError("Non-finite annotations")
    return labels, excluded, edits


def geometry(width: int, height: int) -> dict:
    gain = min(SIZE / height, SIZE / width, 1.0)
    nw, nh = round(width * gain), round(height * gain)
    dw, dh = (SIZE - nw) / 2, (SIZE - nh) / 2
    return {
        "original_wh": [width, height],
        "nominal_gain": gain,
        "resized_wh": [nw, nh],
        "padding_lrtb": [round(dw - 0.1), round(dw + 0.1), round(dh - 0.1), round(dh + 0.1)],
        "effective_xy_scales": [nw / width, nh / height],
    }


def letterbox(rgb: np.ndarray) -> tuple[np.ndarray, dict]:
    height, width = rgb.shape[:2]
    prep = geometry(width, height)
    nw, nh = prep["resized_wh"]
    left, right, top, bottom = prep["padding_lrtb"]
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (width, height) else rgb
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return np.ascontiguousarray(padded.transpose(2, 0, 1)), prep


def padded_targets(gt: np.ndarray, prep: dict) -> np.ndarray:
    left, _, top, _ = prep["padding_lrtb"]
    boxes = gt[:, 1:5] * prep["nominal_gain"] + np.asarray([left, top, left, top])
    xywh = np.concatenate(((boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]), axis=1) / SIZE
    labels = np.concatenate((gt[:, :1], xywh), axis=1).astype(np.float32)
    if not np.isfinite(labels).all() or not ((labels[:, 1:] >= 0) & (labels[:, 1:] <= 1)).all():
        raise ValueError("Invalid normalized targets")
    return labels


def prepare_split(path: Path, split: str, root: Path, emit, forbidden: list[dict] | None = None) -> tuple[list, dict]:
    rows, skipped, edits = [], [], []
    seen_ids, seen_bytes, seen_pixels = set(), set(), set()
    forbidden_ids = {row["id"] for row in forbidden or []}
    forbidden_bytes = {row["image_sha256"] for row in forbidden or []}
    forbidden_pixels = {row["decoded_pixel_sha256"] for row in forbidden or []}
    directory = root / "data" / split
    directory.mkdir(parents=True, exist_ok=True)
    contract = {
        "schema": SCHEMA_VERSION,
        "archive_sha256": SOURCES[split]["sha256"],
        "converter_sha256": sha256(Path(__file__)),
    }
    with zipfile.ZipFile(path) as archive:
        images = validate_archive(archive, split)
        expected = 6471 if split == "train" else 548
        if len(images) != expected:
            raise ValueError(f"Expected {expected} {split} images, found {len(images)}")
        for index, name in enumerate(images):
            ident = PurePosixPath(name).stem
            raw = archive.read(name)
            image_hash = hashlib.sha256(raw).hexdigest()
            with Image.open(io.BytesIO(raw)) as image:
                if image.width * image.height > 50_000_000:
                    raise ValueError("Decoded image exceeds pixel limit")
                rgb = np.asarray(image.convert("RGB"))
            pixel_hash = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
            if split == "train":
                reason = (
                    "validation_overlap"
                    if ident in forbidden_ids or image_hash in forbidden_bytes or pixel_hash in forbidden_pixels
                    else "duplicate_training_image"
                    if ident in seen_ids or image_hash in seen_bytes or pixel_hash in seen_pixels
                    else None
                )
                if reason:
                    skipped.append({"id": ident, "reason": reason})
                    continue
            height, width = rgb.shape[:2]
            annotation = archive.read(f"VisDrone2019-DET-{split}/annotations/{ident}.txt")
            annotation_hash = hashlib.sha256(annotation).hexdigest()
            cache_path = directory / f"{ident}.npy"
            row_path = directory / f"{ident}.json"
            gt, excluded, adjustments = annotations(annotation, width, height, split == "val")
            prep = geometry(width, height)
            labels = padded_targets(gt, prep)
            row = None
            if row_path.exists() and cache_path.exists():
                try:
                    previous = json.loads(row_path.read_text())
                    if (
                        previous["contract"] == contract
                        and previous["image_sha256"] == image_hash
                        and previous["annotation_sha256"] == annotation_hash
                        and previous["decoded_pixel_sha256"] == pixel_hash
                        and previous["gt_original"] == gt.tolist()
                        and previous["target_padded"] == labels.tolist()
                        and previous["prep"] == prep
                        and previous["gt_count"] == len(gt)
                        and previous["excluded_rows"] == excluded
                        and previous["box_adjustments"] == adjustments
                        and previous["cache_sha256"] == sha256(cache_path)
                    ):
                        cached = np.load(cache_path, allow_pickle=False, mmap_mode="r")
                        if cached.dtype == np.uint8 and cached.shape == (3, SIZE, SIZE):
                            row = previous
                            row["cache"] = str(cache_path.resolve())
                except (OSError, ValueError, KeyError):
                    row = None
            if row is None:
                cache, prep = letterbox(rgb)
                temporary = cache_path.with_suffix(".tmp")
                with temporary.open("wb") as handle:
                    np.save(handle, cache, allow_pickle=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                temporary.replace(cache_path)
                row = {
                    "id": ident,
                    "cache": str(cache_path.resolve()),
                    "width": width,
                    "height": height,
                    "gt_original": gt.tolist(),
                    "target_padded": labels.tolist(),
                    "prep": prep,
                    "image_sha256": image_hash,
                    "annotation_sha256": annotation_hash,
                    "decoded_pixel_sha256": pixel_hash,
                    "cache_sha256": sha256(cache_path),
                    "gt_count": len(gt),
                    "excluded_rows": excluded,
                    "box_adjustments": adjustments,
                    "contract": contract,
                }
                atomic_json(row_path, row)
            rows.append(row)
            edits.extend({"id": ident, **item} for item in row["box_adjustments"])
            seen_ids.add(ident)
            seen_bytes.add(image_hash)
            seen_pixels.add(pixel_hash)
            if (index + 1) % 100 == 0 or index + 1 == len(images):
                emit(
                    "DATA",
                    f"Prepared {split} {index + 1}/{len(images)}",
                    prepared=index + 1,
                    total=len(images),
                    retained=len(rows),
                )
    expected_rows, expected_objects = (6469, 343166) if split == "train" else (548, 38759)
    if len(rows) != expected_rows or sum(row["gt_count"] for row in rows) != expected_objects:
        raise ValueError(
            f"Frozen {split} population differs: {len(rows)} images / {sum(row['gt_count'] for row in rows)} objects"
        )
    if split == "train" and (
        len(skipped) != 2
        or any(item["reason"] != "duplicate_training_image" for item in skipped)
        or len(edits) != 1
        or edits[0]["action"] != "exclude_zero_area_after_clip"
    ):
        raise ValueError("Training exclusions differ from frozen protocol")
    return rows, {
        "images": len(rows),
        "objects": expected_objects,
        "skipped": skipped,
        "box_adjustments": edits,
        "overlap_checks": ["id", "byte_sha256", "decoded_RGB_sha256"],
    }


def prepare(root: Path, emit, local_source: Path | None = None) -> dict:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    sources = {key: download(value, root / "downloads", emit, local_source) for key, value in SOURCES.items()}
    checkpoint = root / "C05-tensors-only.pt"
    checkpoint_meta = convert_checkpoint(sources["checkpoint"], checkpoint)
    emit(
        "DATA",
        "C05 inert conversion verified",
        entries=checkpoint_meta["entries"],
        canonical_state_sha256=checkpoint_meta["canonical_state_sha256"],
    )
    val_rows, val_summary = prepare_split(sources["val"], "val", root, emit)
    train_rows, train_summary = prepare_split(sources["train"], "train", root, emit, val_rows)
    result = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": str(checkpoint),
        "checkpoint_metadata": checkpoint_meta,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "class_names": NAMES,
        "sources": SOURCES,
        "train_summary": train_summary,
        "val_summary": val_summary,
        "evaluation_note": "Converted 10-class YOLO metric; original ignored regions preserved but not used by evaluator. Not official VisDrone challenge AP.",
    }
    atomic_json(root / "assets.json", result)
    emit("DATA", "All assets verified", train_images=len(train_rows), validation_images=len(val_rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--local-source", type=Path, help="Offline verification only: search this directory for the pinned sources"
    )
    args = parser.parse_args()

    def emit(stage, message, **fields):
        print(json.dumps({"stage": stage, "message": message, **fields}), flush=True)

    prepare(args.root, emit, args.local_source)


if __name__ == "__main__":
    main()
