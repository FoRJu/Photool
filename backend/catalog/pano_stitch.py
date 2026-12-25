"""
Stitched panoramas of sweeps, as files in the library.

A pano set (catalog/sets.py: grouped by hand, for now) is stitched
(adjust/pano.py) into ``<first frame>-PANO.tif`` beside its frames: a 32-bit
float TIFF in scene-linear light, like an HDR merge (catalog/hdr_merge.py),
whose file writing, filing in the catalog and background jobs it shares. It
borrows the camera look of the sweep's middle frame, less that frame's
vignetting correction (each frame was corrected before it was laid in).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)

SUFFIX = "-PANO.tif"


def stitch_set(catalog, set_id: int, extensions: list[str], progress=None, crop: bool = True) -> dict:
    """Stitch one pano set, file it as the set's cover, and answer what was
    done: ``{"set", "filepath", "frames", "used", "size", "seconds"}``."""
    from adjust import pano
    from catalog import hdr_merge, sets
    from export.engine import _RAW_EXTENSIONS as RAW_EXTENSIONS

    say = progress or (lambda _m: None)
    found = sets.get_set(catalog.db, set_id)
    if found is None:
        raise ValueError("No such set")
    if found["kind"] != "pano":
        raise ValueError("Only a pano set can be stitched")
    frames = sets.bracket_frames(catalog.db, set_id)
    if len(frames) < 2:
        raise ValueError("A panorama needs at least two frames")
    root = Path(catalog.library_root)
    paths = [root / f["filepath"] for f in frames]
    if any(p.suffix.lower() not in RAW_EXTENSIONS for p in paths):
        raise ValueError("Only RAW frames can be stitched for now")
    started = time.time()

    evs = [f["ev"] for f in frames]
    if any(ev is None for ev in evs):
        from thumbnails.extract import _batch_extract_exif

        read = _batch_extract_exif(paths, sets.TAGS)
        evs = [sets.exposure_value(read.get(str(p), {})) for p in paths]

    result = pano.stitch(paths, evs, crop=crop, progress=say)
    middle = frames[len(frames) // 2]["filepath"]
    target = paths[0].with_name(paths[0].stem + SUFFIX)
    say("writing the panorama")
    hdr_merge.write_tiff(target, result["rgb"])
    height, width = result["rgb"].shape[:2]
    del result["rgb"]
    hdr_merge.copy_metadata(root / middle, target)

    rel = target.relative_to(root).as_posix()
    say("adding it to the library")
    hdr_merge.adopt(catalog, set_id, rel, found["folder"], middle, extensions)
    return {"set": set_id, "filepath": rel, "frames": len(frames), "used": len(result["used"]),
            "dropped": [frames[i]["filepath"] for i in result["dropped"]],
            "size": [width, height], "seconds": round(time.time() - started, 1)}


def start(catalog, set_ids: list[int], extensions: list[str], on_done=None) -> str:
    """Stitch the sets one after another in the background (taking turns with
    HDR merges); answers a job id, asked about with hdr_merge.progress."""
    from catalog import hdr_merge

    return hdr_merge.start(catalog, set_ids, extensions, on_done, work=stitch_set)
