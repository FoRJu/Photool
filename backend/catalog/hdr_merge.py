"""
HDR merges of exposure brackets, as files in the library.

A merge (adjust/hdr.py) is written beside its frames as ``<frame>-HDR.tif``: a
32-bit float TIFF in scene-linear light, which the library already reads as
it reads a linear film scan (export/scans.py). It goes into the catalog like
any photograph, joins its set as the set's cover (catalog/sets.py), and takes
the set's stars, flag, label and tags. The frames are not changed or moved.

Merging a set again writes the same file again. Merges run one at a time, in
the background, as a job whose progress can be asked for.
"""

from __future__ import annotations

import logging
import subprocess
import threading
import time
import uuid
import zlib
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

SUFFIX = "-HDR.tif"

# job id -> progress. In memory: a job is only worth asking about while the
# process that runs it is alive.
_jobs: dict[str, dict] = {}
_one_at_a_time = threading.Lock()


def write_tiff(path: Path, rgb: np.ndarray, workers: int = 8) -> None:
    """A linear float picture as a 32-bit float TIFF, compressed without loss
    (deflate with the floating-point predictor), the way export/scans.py reads
    it back. Written to a temporary name first, so a merge that fails halfway
    leaves no broken file.

    Encoded here rather than by OpenCV or tifffile: OpenCV compresses on one
    thread (89 s for a 130 MP panorama), and tifffile needs the imagecodecs
    package for the floating-point predictor, without which the file is half
    as big again. The predictor is a byte shuffle and a difference (Adobe's
    TIFF Technical Note 3), and the strips compress side by side (zlib lets go
    of the interpreter while it works)."""
    from concurrent.futures import ThreadPoolExecutor

    data = _half_precision(rgb)
    height, width = data.shape[:2]
    rows = max(1, min(height, (1 << 20) // (width * 12)))      # strips of about a megabyte
    starts = list(range(0, height, rows))

    def strip(y: int) -> bytes:
        return zlib.compress(_float_predict(data[y:y + rows]), 6)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        strips = list(pool.map(strip, starts))
    del data

    tmp = path.with_name(path.name + ".part")
    try:
        with open(tmp, "wb") as f:
            f.write(_tiff_header(width, height, rows, [len(b) for b in strips]))
            for b in strips:
                f.write(b)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _float_predict(block: np.ndarray) -> bytes:
    """Rows of float32 RGB through the TIFF floating-point predictor: each
    row's bytes regrouped most significant first (byte planes, big-endian
    order), then each byte less the one three before it."""
    h = block.shape[0]
    planes = block.astype("<f4", copy=False).view(np.uint8).reshape(h, -1, 4)[:, :, ::-1]
    planes = np.ascontiguousarray(planes.transpose(0, 2, 1)).reshape(h, -1)
    out = planes.copy()
    out[:, 3:] -= planes[:, :-3]
    return out.tobytes()


def _tiff_header(width: int, height: int, rows: int, sizes: list[int]) -> bytes:
    """A little-endian baseline TIFF header and its one directory, for strips of
    ``sizes`` bytes that follow it in order."""
    import struct

    n = len(sizes)
    software = b"Photool\x00"
    tags = 14
    ifd_at = 8
    after = ifd_at + 2 + tags * 12 + 4
    bps_at = after
    fmt_at = bps_at + 6
    soft_at = fmt_at + 6
    offsets_at = soft_at + len(software)
    counts_at = offsets_at + 4 * n
    data_at = counts_at + 4 * n
    offsets, at = [], data_at
    for size in sizes:
        offsets.append(at)
        at += size
    if at >= 1 << 32:
        raise ValueError("too big for a TIFF")

    def tag(code, kind, count, value):
        # kind 3 = SHORT, 4 = LONG, 2 = ASCII
        if kind == 3 and count == 1:
            return struct.pack("<HHIHH", code, kind, count, value, 0)
        return struct.pack("<HHII", code, kind, count, value)

    entries = [
        tag(256, 4, 1, width), tag(257, 4, 1, height), tag(258, 3, 3, bps_at),
        tag(259, 3, 1, 8),                         # deflate
        tag(262, 3, 1, 2),                         # RGB
        tag(273, 4, n, offsets_at) if n > 1 else tag(273, 4, 1, offsets[0]),
        tag(277, 3, 1, 3), tag(278, 4, 1, rows),
        tag(279, 4, n, counts_at) if n > 1 else tag(279, 4, 1, sizes[0]),
        tag(284, 3, 1, 1),                         # chunky
        tag(305, 2, len(software), soft_at),
        tag(317, 3, 1, 3),                         # floating-point predictor
        tag(339, 3, 3, fmt_at),                    # IEEE float
        tag(296, 3, 1, 1),                         # no resolution unit
    ]
    entries.sort(key=lambda e: struct.unpack("<H", e[:2])[0])
    head = b"II*\x00" + struct.pack("<I", ifd_at)
    ifd = struct.pack("<H", tags) + b"".join(entries) + struct.pack("<I", 0)
    extra = (struct.pack("<3H", 32, 32, 32) + struct.pack("<3H", 3, 3, 3) + software
             + struct.pack(f"<{n}I", *offsets) + struct.pack(f"<{n}I", *sizes))
    return head + ifd + extra


# The mantissa bits a merge keeps: a half float's ten (OpenEXR's precision,
# about a thousand steps a stop; at most 0.05% off). The rest is noise, which
# does not compress: a merge keeping all 23 is about twice the size.
KEEP_BITS = 10


def _half_precision(rgb: np.ndarray) -> np.ndarray:
    """``rgb`` as float32, each value rounded to KEEP_BITS of mantissa."""
    out = np.ascontiguousarray(rgb, dtype=np.float32).copy()
    bits = out.view(np.uint32)
    drop = 23 - KEEP_BITS
    bits += np.uint32(1 << (drop - 1))
    bits &= np.uint32((0xFFFFFFFF << drop) & 0xFFFFFFFF)
    return out


def copy_metadata(source: Path, target: Path) -> None:
    """The frame's EXIF (camera, lens, when, exposure) onto the merge, so the
    library files and sorts it beside its frames. Not its orientation: the
    merge is written upright. Not its maker notes: they would mark the merge as
    a frame of a bracket."""
    from exiftool_path import ensure_on_path

    ensure_on_path()
    cmd = ["exiftool", "-q", "-overwrite_original", "-TagsFromFile", str(source),
                                "-EXIF:all", "--Orientation", "--MakerNotes", "--ExifImageWidth",
                                "--ExifImageHeight", "-Orientation#=1",
                                str(target)]
    try:
        subprocess.run(cmd, capture_output=True, timeout=120)
    except Exception as e:
        logger.warning(f"Could not copy the metadata of {source.name} to {target.name}: {e}")


def merge_set(catalog, set_id: int, extensions: list[str], progress=None) -> dict:
    """Merge one exposure set, file it in the catalog as the set's cover, and
    answer what was done: ``{"set", "filepath", "aligned", "frames", "seconds"}``."""
    from adjust import hdr
    from catalog import sets

    say = progress or (lambda _m: None)
    found = sets.get_set(catalog.db, set_id)
    if found is None:
        raise ValueError("No such set")
    if found["kind"] != "exposure":
        raise ValueError("Only an exposure bracket can be merged")
    frames = sets.bracket_frames(catalog.db, set_id)
    if len(frames) < 2:
        raise ValueError("A merge needs at least two frames")
    root = Path(catalog.library_root)
    missing = [Path(f["filepath"]).name for f in frames if not (root / f["filepath"]).exists()]
    if missing:
        raise ValueError(f"No longer on the disk: {', '.join(missing)}")
    started = time.time()

    evs = [f["ev"] for f in frames]
    if any(ev is None for ev in evs):
        from thumbnails.extract import _batch_extract_exif

        read = _batch_extract_exif([root / f["filepath"] for f in frames], sets.TAGS)
        evs = [sets.exposure_value(read.get(str(root / f["filepath"]), {})) for f in frames]
        if any(ev is None for ev in evs):
            raise ValueError("The frames do not say how they were exposed")

    # The reference: the middle exposure, the frame the camera metered.
    order = sorted(range(len(frames)), key=lambda i: evs[i])
    reference = order[len(order) // 2]
    decoded = []
    for i, f in enumerate(frames):
        say(f"reading frame {i + 1} of {len(frames)}")
        decoded.append(hdr.decode(root / f["filepath"], evs[i]))
    result = hdr.merge(decoded, reference, say)
    del decoded

    ref_path = root / frames[reference]["filepath"]
    target = ref_path.with_name(ref_path.stem + SUFFIX)
    say("writing the merge")
    write_tiff(target, result["rgb"])
    del result["rgb"]
    copy_metadata(ref_path, target)

    rel = target.relative_to(root).as_posix()
    say("adding it to the library")
    adopt(catalog, set_id, rel, found["folder"], frames[reference]["filepath"], extensions)
    return {"set": set_id, "filepath": rel, "aligned": result["aligned"], "frames": len(frames),
            "shifts": [round(s, 1) for s in result["shifts"]], "seconds": round(time.time() - started, 1)}


def adopt(catalog, set_id: int, rel: str, folder: str, frame: str, extensions: list[str]) -> None:
    """File ``rel``, just written, in the catalog as the merge of set
    ``set_id``, with the stars, flag, label and tags of its frame ``frame``."""
    from catalog import sets

    # Joined to its set before it is indexed: a thumbnail made the moment it is
    # in the catalog must already know it is a merge, to draw it with its look.
    sets.attach_merge(catalog.db, set_id, rel)
    file_beside(catalog, rel, folder, frame, extensions)


def file_beside(catalog, rel: str, folder: str, frame: str, extensions: list[str]) -> None:
    """Index ``rel``, just written in ``folder``, with the stars, flag, label
    and tags of the frame ``frame``."""
    from thumbnails.extract import get_exif_summary

    catalog.index_folder(folder, extensions, exif_extractor=get_exif_summary)
    if catalog.db.get_photo(rel) is None:
        raise RuntimeError("The file was written but could not be added to the library")
    # The set's marks, which every frame carries, onto it too.
    ref_rec = catalog.db.get_photo(frame)
    if ref_rec is not None:
        catalog.db.set_rating(rel, ref_rec.rating)
        catalog.db.set_flag(rel, ref_rec.flag)
        catalog.db.set_color_label(rel, ref_rec.color_label)
        tags = catalog.db.get_tags_for_filepaths([ref_rec.filepath]).get(ref_rec.filepath, [])
        if tags:
            catalog.db.set_photo_tags(rel, tags)
        catalog._sync_to_xmp(rel)


# ── Jobs ─────────────────────────────────────────────────────────────

def start(catalog, set_ids: list[int], extensions: list[str], on_done=None, work=None) -> str:
    """Merge the sets one after another in the background; answers a job id.
    ``work(catalog, set_id, extensions, progress)`` does one set (merge_set
    when None; catalog/pano_stitch.py passes its own). Jobs of either kind
    take turns: each holds several gigabytes while it runs."""
    work = work or merge_set
    job_id = uuid.uuid4().hex[:12]
    state = {"id": job_id, "status": "running", "total": len(set_ids), "done": 0, "failed": 0,
             "current": None, "step": "", "merged": [], "errors": [], "started_at": time.time()}
    _jobs[job_id] = state

    def run():
        with _one_at_a_time:
            for set_id in set_ids:
                state["current"] = set_id
                try:
                    out = work(catalog, set_id, extensions, lambda m: state.__setitem__("step", m))
                    state["merged"].append(out)
                except Exception as e:
                    logger.exception(f"HDR merge of set {set_id} failed")
                    state["failed"] += 1
                    state["errors"].append({"set": set_id, "error": str(e)})
                state["done"] += 1
            state.update(status="done", current=None, step="")
        if on_done:
            try:
                on_done(state)
            except Exception:
                pass

    threading.Thread(target=run, name=f"hdr-merge-{job_id}", daemon=True).start()
    return job_id


def progress(job_id: str) -> Optional[dict]:
    state = _jobs.get(job_id)
    return None if state is None else dict(state)
