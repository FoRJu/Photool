"""
Stitched panoramas of sweeps, as files in the library.

A pano set (catalog/sets.py: grouped by hand, for now) is stitched
(adjust/pano.py) into ``<first frame>-PANO.tif`` beside its frames: a 32-bit
float TIFF in scene-linear light, like an HDR merge (catalog/hdr_merge.py),
whose file writing, filing in the catalog and background jobs it shares. It
borrows the camera look of the sweep's middle frame, less that frame's
vignetting correction (each frame was corrected before it was laid in).

A full circle stitched on a sphere can also be drawn as a little planet
(adjust/pano.py planet) from its panorama file, at the size and turn the
person picks over a preview: ``<first frame>-PLANET.tif``, a photo of its own
beside the set, with the panorama's look.
"""

from __future__ import annotations

import functools
import logging
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

SUFFIX = "-PANO.tif"
PLANET_SUFFIX = "-PLANET.tif"


def stitch_set(catalog, set_id: int, extensions: list[str], progress=None, crop: bool = True,
               projection: str = "spherical") -> dict:
    """Stitch one pano set on ``projection`` (adjust/pano.py PROJECTIONS),
    file it as the set's cover, and answer what was done: ``{"set",
    "filepath", "frames", "used", "size", "seconds", "planet"}``. A frame whose
    file has gone is left out, and named in ``missing``."""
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
    root = Path(catalog.library_root)
    missing = [f["filepath"] for f in frames if not (root / f["filepath"]).exists()]
    frames = [f for f in frames if f["filepath"] not in missing]
    if len(frames) < 2:
        raise ValueError("A panorama needs at least two frames"
                         + (f"; {len(missing)} of this one's are no longer on the disk" if missing else ""))
    paths = [root / f["filepath"] for f in frames]
    if any(p.suffix.lower() not in RAW_EXTENSIONS for p in paths):
        raise ValueError("Only RAW frames can be stitched for now")
    started = time.time()

    evs = [f["ev"] for f in frames]
    if any(ev is None for ev in evs):
        from thumbnails.extract import _batch_extract_exif

        read = _batch_extract_exif(paths, sets.TAGS)
        evs = [sets.exposure_value(read.get(str(p), {})) for p in paths]

    if projection not in pano.PROJECTIONS:
        raise ValueError(f"No such projection: {projection}")
    result = pano.stitch(paths, evs, projection=projection, crop=crop, progress=say)
    middle = frames[len(frames) // 2]["filepath"]
    target = paths[0].with_name(paths[0].stem + SUFFIX)
    say("writing the panorama")
    hdr_merge.write_tiff(target, result["rgb"])
    height, width = result["rgb"].shape[:2]
    del result["rgb"]
    hdr_merge.copy_metadata(root / middle, target)

    rel = target.relative_to(root).as_posix()
    say("adding it to the library")
    sets.set_geometry(catalog.db, set_id, result["geometry"])
    hdr_merge.adopt(catalog, set_id, rel, found["folder"], middle, extensions)
    return {"set": set_id, "filepath": rel, "frames": len(frames), "used": len(result["used"]),
            "dropped": [frames[i]["filepath"] for i in result["dropped"]], "missing": missing,
            "size": [width, height], "seconds": round(time.time() - started, 1),
            "projection": projection, "planet": pano.closes_circle(result["geometry"])}


def start(catalog, set_ids: list[int], extensions: list[str], on_done=None,
          projection: str = "spherical") -> str:
    """Stitch the sets one after another in the background (taking turns with
    HDR merges); answers a job id, asked about with hdr_merge.progress."""
    from catalog import hdr_merge

    return hdr_merge.start(catalog, set_ids, extensions, on_done,
                           work=functools.partial(stitch_set, projection=projection))


# ── Little planets ───────────────────────────────────────────────────

def _planet_source(catalog, set_id: int) -> tuple[Path, dict, str]:
    """The panorama file of set ``set_id`` and where it lies on its sphere;
    raises ValueError when the set has none a planet can be made from."""
    from adjust import pano
    from catalog import sets

    rel = sets.merge_of(catalog.db, set_id)
    geometry = sets.geometry_of(catalog.db, set_id)
    if rel is None or not rel.endswith(SUFFIX):
        raise ValueError("Stitch the sweep first")
    if not pano.closes_circle(geometry):
        raise ValueError("A little planet needs a full circle stitched as Spherical")
    return Path(catalog.library_root) / rel, geometry, rel


def planet_set(catalog, set_id: int, extensions: list[str], progress=None,
               size: float = 0.6, turn: float = 0.0) -> dict:
    """Draw set ``set_id``'s panorama as a little planet, write it beside the
    set as ``<first frame>-PLANET.tif`` and file it; answers ``{"set",
    "filepath", "size", "seconds"}``."""
    from adjust import pano
    from catalog import hdr_merge, sets
    from export import scans

    say = progress or (lambda _m: None)
    started = time.time()
    source, geometry, rel = _planet_source(catalog, set_id)
    say("reading the panorama")
    rgb = scans.read_linear(source)
    if rgb is None:
        raise ValueError("The panorama file could not be read")
    say("drawing the planet")
    out = pano.planet(rgb, geometry, size=size, turn=turn)
    del rgb
    target = source.with_name(source.name[:-len(SUFFIX)] + PLANET_SUFFIX)
    say("writing the planet")
    hdr_merge.write_tiff(target, out)
    side = out.shape[0]
    del out
    frames = sets.bracket_frames(catalog.db, set_id)
    root = Path(catalog.library_root)
    middle = frames[len(frames) // 2]["filepath"] if frames else rel
    hdr_merge.copy_metadata(root / middle, target)
    say("adding it to the library")
    planet_rel = target.relative_to(root).as_posix()
    hdr_merge.file_beside(catalog, planet_rel, planet_rel.rsplit("/", 1)[0] if "/" in planet_rel else "",
                          middle, extensions)
    return {"set": set_id, "filepath": planet_rel, "size": [side, side],
            "seconds": round(time.time() - started, 1)}


def start_planet(catalog, set_id: int, extensions: list[str], size: float, turn: float, on_done=None) -> str:
    from catalog import hdr_merge

    return hdr_merge.start(catalog, [set_id], extensions, on_done,
                           work=functools.partial(planet_set, size=size, turn=turn))


# The small copy of a panorama the planet preview is drawn from, kept for the
# next turn of the slider: (path, modified, size) -> picture.
_preview_copy: dict = {}
_preview_lock = threading.Lock()
PREVIEW_SIDE = 900


def planet_preview(catalog, set_id: int, cache, size: float = 0.6, turn: float = 0.0) -> bytes:
    """A JPEG of set ``set_id``'s little planet at ``size`` and ``turn``,
    PREVIEW_SIDE square, drawn from the panorama's preview thumbnail (its look
    as the grid shows it), for picking them before the full one is made."""
    import cv2
    import numpy as np

    from adjust import pano
    from thumbnails import ThumbnailSize
    from thumbnails.extract import get_thumbnail

    source, geometry, _ = _planet_source(catalog, set_id)
    key = (str(source), source.stat().st_mtime)
    with _preview_lock:
        img = _preview_copy.get(key)
    if img is None:
        data = get_thumbnail(source, cache, ThumbnailSize.PREVIEW)
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        if img is None:
            raise ValueError("The panorama has no picture yet")
        with _preview_lock:
            _preview_copy.clear()
            _preview_copy[key] = img
    out = pano.planet(img, geometry, size=size, turn=turn, side=PREVIEW_SIDE)
    ok, jpeg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return jpeg.tobytes()
