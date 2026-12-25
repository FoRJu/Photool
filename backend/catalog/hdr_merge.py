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
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

SUFFIX = "-HDR.tif"

# job id -> progress. In memory: a job is only worth asking about while the
# process that runs it is alive.
_jobs: dict[str, dict] = {}
_one_at_a_time = threading.Lock()


def write_tiff(path: Path, rgb: np.ndarray) -> None:
    """A linear float picture as a 32-bit float TIFF, compressed without loss
    (deflate with the floating-point predictor), the way export/scans.py reads
    it back. Encoded in memory (OpenCV cannot open a path with characters
    outside the system's code page) and written to a temporary name first, so
    a merge that fails halfway leaves no broken file."""
    import cv2

    ok, data = cv2.imencode(".tiff", _half_precision(rgb[..., ::-1]), [
        cv2.IMWRITE_TIFF_COMPRESSION, cv2.IMWRITE_TIFF_COMPRESSION_ADOBE_DEFLATE,
        cv2.IMWRITE_TIFF_PREDICTOR, cv2.IMWRITE_TIFF_PREDICTOR_FLOATINGPOINT])
    if not ok:
        raise RuntimeError("the merge could not be encoded as TIFF")
    tmp = path.with_name(path.name + ".part")
    try:
        tmp.write_bytes(data.tobytes())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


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
                                "-EXIF:all", "--Orientation", "--MakerNotes", "-Orientation#=1",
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
    folder = found["folder"]
    say("adding it to the library")
    from thumbnails.extract import get_exif_summary

    # Joined to its set before it is indexed: a thumbnail made the moment it is
    # in the catalog must already know it is a merge, to draw it with its look.
    sets.attach_merge(catalog.db, set_id, rel)
    catalog.index_folder(folder, extensions, exif_extractor=get_exif_summary)
    if catalog.db.get_photo(rel) is None:
        raise RuntimeError("The merge was written but could not be added to the library")
    # The set's marks, which every frame carries, onto the merge too.
    ref_rec = catalog.db.get_photo(frames[reference]["filepath"])
    if ref_rec is not None:
        catalog.db.set_rating(rel, ref_rec.rating)
        catalog.db.set_flag(rel, ref_rec.flag)
        catalog.db.set_color_label(rel, ref_rec.color_label)
        tags = catalog.db.get_tags_for_filepaths([ref_rec.filepath]).get(ref_rec.filepath, [])
        if tags:
            catalog.db.set_photo_tags(rel, tags)
        catalog._sync_to_xmp(rel)
    return {"set": set_id, "filepath": rel, "aligned": result["aligned"], "frames": len(frames),
            "shifts": [round(s, 1) for s in result["shifts"]], "seconds": round(time.time() - started, 1)}


# ── Jobs ─────────────────────────────────────────────────────────────

def start(catalog, set_ids: list[int], extensions: list[str], on_done=None) -> str:
    """Merge the sets one after another in the background; answers a job id."""
    job_id = uuid.uuid4().hex[:12]
    state = {"id": job_id, "status": "running", "total": len(set_ids), "done": 0, "failed": 0,
             "current": None, "step": "", "merged": [], "errors": [], "started_at": time.time()}
    _jobs[job_id] = state

    def run():
        with _one_at_a_time:
            for set_id in set_ids:
                state["current"] = set_id
                try:
                    out = merge_set(catalog, set_id, extensions, lambda m: state.__setitem__("step", m))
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
