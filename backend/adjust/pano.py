"""Stitching the frames of a sweep into one linear panorama.

OpenCV's stitching pipeline, run step by step rather than through
``cv2.Stitcher``, which only takes 8-bit pictures: the frames are found and
fitted to one another on small display copies, and the full-size frames are
then warped in linear light and laid together one at a time, so a sweep of
twenty RAWs never has to be in memory at once.

1. Each frame is decoded at half size, made into an 8-bit display copy and
   shrunk to WORK_SIZE.
2. SIFT features, matched between every pair (a sweep of several rows meets
   itself above and below, not only side to side), keep the largest group of
   frames that fit together, estimate each frame's rotation and focal length
   and refine them all at once (bundle adjustment), then level the horizon.
3. Seams: on still smaller copies, a graph cut picks where each frame gives
   way to the next, along lines where the two agree, so that someone who
   walked, or a strap at the edge of one frame, is left out rather than
   doubled.
   Before any of it, each frame is corrected for its lens as the camera
   corrects its own JPEG (adjust.lens, adjust.look): the fit assumes a
   perfect lens, and a frame's darker corners, uncorrected, show as a band
   at every frame in a sky.
4. Each full-size frame is decoded linear, lens-corrected, brought to the first frame's
   exposure (from its EXIF: a sweep shot in an automatic mode differs frame
   to frame), warped onto the sphere and added in, feathered across its seam.
5. Cropped to the largest rectangle the frames cover.

The sweep can be laid on a sphere (the default: any sweep, a full circle or
several rows), a cylinder (straight up-and-down lines stay straight, a tall
sweep stretches at the top and bottom) or flat (every straight line stays
straight, for a sweep no wider than FLAT_MAX_ACROSS). A full circle laid on
a sphere can then be drawn as a little planet (:func:`planet`): the ground
seen from above, the horizon a ring and the sky around it.

A sweep that tilts up or down, rather than turning sideways, is laid out on
its side: the sphere's poles go to the left and right of it instead of above
and below. On an upright sphere the frames near straight up would be smeared
all the way round the pole. The finished picture is turned upright again.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

# The long side of the copies the frames are matched on, and the seams found on.
WORK_SIZE = 1200

# What a sweep can be laid on, by the name the person picks: OpenCV's warper.
PROJECTIONS = {"spherical": "spherical", "cylindrical": "cylindrical", "flat": "plane"}
# How much of the view a flat panorama can hold, in degrees: past this, the
# frames at its edges stretch without end (a flat picture of 180° is
# infinitely wide).
FLAT_MAX_ACROSS = 120.0
FLAT_MAX_DOWN = 100.0
SEAM_SIZE = 400
# How confident a pair's match has to be to join the sweep (OpenCV's own), and
# the matcher's threshold: below OpenCV's 0.65 for SIFT, which on a three-row
# R6 sweep left out three frames of the bottom row (plain asphalt); the
# confidence above still keeps out a pair that does not truly fit.
CONF_THRESH = 1.0
MATCH_CONF = 0.5
# The least contrast a feature needs: below OpenCV's 0.04, which finds a few
# dozen in a frame of soft cloud and loses the sky half of a sweep. A frame with
# plenty to hold on to keeps only its strongest anyway.
SIFT_CONTRAST = 0.01
# How far across a seam the frames are blended, as a fraction of a frame's
# long side (about 60 px on an R6 frame): wide enough to hide a step in
# brightness, narrow enough not to double what moved.
FEATHER = 0.01
# The most pixels a panorama is laid at (before cropping). A float TIFF of
# more than about 4 GB cannot be written; 300 MP is 3.6 GB, and a canvas that
# size holds about 5 GB while it is laid. A sweep that would come out bigger
# is laid a little smaller instead (the full-size frames shrunk first).
MAX_PIXELS = 300_000_000


def _display8(rgb: np.ndarray, scale: Optional[float] = None) -> np.ndarray:
    """A linear picture as an 8-bit display copy (BGR), for matching only;
    ``scale`` the level shown as white (its own 99.5th percentile when None)."""
    scale = scale or float(np.percentile(rgb, 99.5)) or 1.0
    shown = np.clip(rgb / scale, 0, 1) ** (1 / 2.2)
    return (shown[..., ::-1] * 255 + 0.5).astype(np.uint8)


def _resize_long(img: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    import cv2

    scale = min(1.0, size / max(img.shape[:2]))
    if scale >= 1.0:
        return img, 1.0
    out = cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)),
                     interpolation=cv2.INTER_AREA)
    return out, scale


def decode_small(path: Path) -> np.ndarray:
    """A RAW frame at half size, linear sRGB, upright (for matching)."""
    import rawpy

    from export.engine import _srgb_from_camera

    with rawpy.imread(str(path)) as raw:
        matrix = _srgb_from_camera(raw)
        options = dict(use_camera_wb=True, no_auto_bright=True, output_bps=16, gamma=(1, 1),
                       half_size=True, highlight_mode=rawpy.HighlightMode.Clip, adjust_maximum_thr=0.0)
        if matrix is not None:
            options["output_color"] = rawpy.ColorSpace.raw
        cam = raw.postprocess(**options)
    cam = cam.astype(np.float32) * np.float32(1 / 65535)
    return cam if matrix is None else np.clip(cam @ matrix.T, 0.0, None).astype(np.float32)


def decode_full(path: Path) -> np.ndarray:
    from adjust import hdr

    return hdr.decode(path, 0.0).rgb


def lens_correction(path: Path, small: np.ndarray) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """How the camera corrects the lens of the frame ``path`` (learned from its
    own JPEG against ``small``, a decode of it), as a function of a decode at
    any size: vignetting, then distortion. Every frame of a sweep is shot with
    the same lens at the same focal length, so one frame's answer serves them
    all. None when the camera's JPEG has nothing to teach."""
    from adjust import lens as lens_model
    from export.engine import camera_look_for, lens_profile

    try:
        look = camera_look_for(path, small)
        profile = lens_profile(path, small)
    except Exception as e:
        logger.info(f"No lens correction for the sweep from {path.name}: {e}")
        return None
    model = lens_model.model_for({"lens_profile": 1}, profile, small.shape[1] / small.shape[0]) if profile else None
    if (look is None or not any(look.vignette)) and model is None:
        return None

    import cv2

    from adjust.look import lens_gain

    # Every frame is the same size: the gain and the maps are made once a size.
    made: dict = {}

    def correct(rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        if (h, w) not in made:
            gain = lens_gain((h, w), look.vignette) if look is not None and any(look.vignette) else None
            maps = lens_model.maps(model, (w, h), (0.0, 0.0, 1.0, 1.0), (h, w)) if model is not None else None
            made[(h, w)] = (gain, maps)
        gain, maps = made[(h, w)]
        if gain is not None:
            rgb = rgb * gain[..., None]
        if maps is not None:
            rgb = cv2.remap(np.ascontiguousarray(rgb, dtype=np.float32), maps[0], maps[1],
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return rgb.astype(np.float32, copy=False)
    return correct


def _too_good_kept(pairs):
    """The matcher's pairs, with those it set aside for matching too well put
    back. OpenCV takes a pair whose matches are nearly all consistent (a
    confidence over 3) for two shots of the same view and drops it; in a set
    grouped as a sweep it is two neighbours that overlap well, which a sharp
    sweep from a tripod can be, and dropping it loses a frame."""
    for m in pairs:
        if m.confidence == 0 and m.num_inliers >= 16 and m.H is not None and np.asarray(m.H).size == 9:
            m.confidence = min(3.0, m.num_inliers / (8 + 0.3 * len(m.matches)))
    return pairs


class Fit:
    """How the frames of a sweep fit together: which were used, each one's
    camera (focal length, principal point, rotation) at full size, and the
    seams, at SEAM_SIZE. ``turned``: laid out on its side, as a sweep up or
    down is (see tilts); what is laid has to be turned a quarter clockwise."""

    def __init__(self, used, cameras, warp_scale, seam_masks, seam_corners, seam_scale, full_sizes,
                 turned=False):
        self.turned = turned
        self.used = used
        self.cameras = cameras
        self.warp_scale = warp_scale
        self.seam_masks = seam_masks
        self.seam_corners = seam_corners
        self.seam_scale = seam_scale          # seam copy / full size
        self.full_sizes = full_sizes


def fit(smalls: list[np.ndarray], full_sizes: list[tuple[int, int]], projection: str = "spherical") -> Fit:
    """Fit the frames together from their small linear copies.

    ``full_sizes``: each frame's full (width, height). Raises ValueError when
    fewer than two frames fit."""
    import cv2

    # One white for every frame: the same scene at the same exposure should
    # look the same in each, or a plain patch matches less well.
    white = float(np.percentile(np.concatenate([s[::8, ::8].ravel() for s in smalls]), 99.5)) or 1.0
    work, work_scales = [], []
    for img, (fw, fh) in zip(smalls, full_sizes):
        shown, _ = _resize_long(_display8(img, white), WORK_SIZE)
        work.append(shown)
        work_scales.append(shown.shape[1] / fw)
    work_scale = work_scales[0]

    finder = cv2.SIFT_create(nfeatures=4000, contrastThreshold=SIFT_CONTRAST)
    features = [cv2.detail.computeImageFeatures2(finder, img) for img in work]
    matcher = cv2.detail_BestOf2NearestMatcher(False, MATCH_CONF)
    pairs = _too_good_kept(matcher.apply2(features))
    matcher.collectGarbage()
    used = [int(i) for i in np.asarray(cv2.detail.leaveBiggestComponent(features, pairs, CONF_THRESH)).ravel()]
    if len(used) < 2:
        raise ValueError("The frames do not overlap enough to be stitched")
    if len(used) < len(work):
        features = [features[i] for i in used]
        work = [work[i] for i in used]
        pairs = _too_good_kept(matcher.apply2(features))
        matcher.collectGarbage()

    ok, cameras = cv2.detail_HomographyBasedEstimator().apply(features, pairs, None)
    if not ok:
        raise ValueError("The frames could not be fitted together")
    for cam in cameras:
        cam.R = cam.R.astype(np.float32)
    adjuster = cv2.detail_BundleAdjusterRay()
    adjuster.setConfThresh(CONF_THRESH)
    refine = np.zeros((3, 3), np.uint8)
    refine[0, 0] = refine[0, 1] = refine[0, 2] = refine[1, 1] = refine[1, 2] = 1
    adjuster.setRefinementMask(refine)
    ok, cameras = adjuster.apply(features, pairs, cameras)
    if not ok:
        raise ValueError("The frames could not be fitted together")
    work_sizes = [(w.shape[1], w.shape[0]) for w in work]
    turned = tilts(cameras, work_sizes)
    if turned:
        rotations = _on_its_side([c.R for c in cameras])
    else:
        rotations = cv2.detail.waveCorrect([np.copy(c.R) for c in cameras], cv2.detail.WAVE_CORRECT_HORIZ)
    for cam, r in zip(cameras, rotations):
        cam.R = r
    warp_scale = float(np.median([c.focal for c in cameras]))
    if projection == "plane":
        # Measured as laid: a sweep on its side runs along the wide way.
        along, over = span_of(cameras, [(h, w) for w, h in work_sizes] if turned else work_sizes, warp_scale)
        across, down = (over, along) if turned else (along, over)
        if along > FLAT_MAX_ACROSS or over > FLAT_MAX_DOWN:
            raise ValueError(f"This sweep is too wide to lay flat ({min(across, 360):.0f}° across, "
                             f"{min(down, 360):.0f}° up and down; "
                             f"flat holds up to {FLAT_MAX_ACROSS:.0f}° by {FLAT_MAX_DOWN:.0f}°)")

    # Seams, on smaller copies of the frames warped as they will be.
    seam_scale = min(1.0, SEAM_SIZE / max(work[0].shape[:2])) * work_scale
    aspect = seam_scale / work_scale
    warper = cv2.PyRotationWarper(projection, warp_scale * aspect)
    corners, warped, masks = [], [], []
    for img, cam in zip(work, cameras):
        small = cv2.resize(img, (round(img.shape[1] * aspect), round(img.shape[0] * aspect)),
                           interpolation=cv2.INTER_AREA)
        k = cam.K().astype(np.float32)
        k[0, 0] *= aspect; k[0, 2] *= aspect; k[1, 1] *= aspect; k[1, 2] *= aspect
        corner, img_w = warper.warp(small, k, cam.R, cv2.INTER_LINEAR, cv2.BORDER_REFLECT)
        _, mask_w = warper.warp(np.full(small.shape[:2], 255, np.uint8), k, cam.R,
                                cv2.INTER_NEAREST, cv2.BORDER_CONSTANT)
        corners.append(corner)
        warped.append(img_w.astype(np.float32))
        masks.append(mask_w)
    seams = cv2.detail_GraphCutSeamFinder("COST_COLOR").find(warped, corners, masks)
    seams = [m.get() if hasattr(m, "get") else np.asarray(m) for m in seams]

    # Cameras to full size.
    for cam in cameras:
        cam.focal /= work_scale
        cam.ppx /= work_scale
        cam.ppy /= work_scale
    return Fit(used, cameras, warp_scale / work_scale, seams, corners, seam_scale,
               [full_sizes[i] for i in used], turned)


def tilts(cameras, sizes: list[tuple[int, int]]) -> bool:
    """Whether the sweep goes up or down rather than sideways: one column of
    frames, running at least twice as far along the frames' own up and down as
    across them. Told from the frames alone, so it holds for a sweep that goes
    straight up and over, and for a camera that did not note which way up it
    was held."""
    rotations = [np.asarray(c.R, np.float64) for c in cameras]
    right, down, ahead = _sweep_axes(rotations)
    looks = np.array([r[:, 2] for r in rotations])
    aside = np.arcsin(np.clip(looks @ right, -1, 1))
    along = _angles_along(looks, down, ahead)
    half_w = max(np.arctan(w / 2 / c.focal) for c, (w, _) in zip(cameras, sizes))
    return bool(np.ptp(aside) < half_w and np.ptp(along) > 2 * np.ptp(aside))


def _angles_along(looks: np.ndarray, down: np.ndarray, ahead: np.ndarray) -> np.ndarray:
    """How far along the sweep each frame looks, in radians from ``ahead``."""
    return np.arctan2(looks @ down, looks @ ahead)


def _sweep_axes(rotations: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(right, down, ahead) of a sweep up or down: right as the frames have it
    on average, ahead the middle of the way it goes."""
    right = np.sum([r[:, 0] for r in rotations], axis=0)
    size = np.linalg.norm(right)
    # (A full turn sideways has no right of its own; any will do, it is not a tilt.)
    right = right / size if size > 1e-6 else rotations[0][:, 0]
    # The middle of the sweep: across the widest gap between the ways the frames look.
    ahead = rotations[0][:, 2] - (rotations[0][:, 2] @ right) * right
    size = np.linalg.norm(ahead)
    ahead = ahead / size if size > 1e-6 else np.cross(right, rotations[0][:, 1])
    ahead /= np.linalg.norm(ahead)
    down = np.cross(ahead, right)
    angles = np.sort(np.mod(_angles_along(np.array([r[:, 2] for r in rotations]), down, ahead), 2 * np.pi))
    gaps = np.diff(np.concatenate([angles, angles[:1] + 2 * np.pi]))
    widest = int(np.argmax(gaps))
    middle = angles[widest] + gaps[widest] / 2 + np.pi
    ahead, down = (np.cos(middle) * ahead + np.sin(middle) * down,
                   np.cos(middle) * down - np.sin(middle) * ahead)
    return right, down, ahead


def _on_its_side(rotations) -> list[np.ndarray]:
    """The frames' rotations, turned so that a sweep up or down runs sideways:
    down to the right, and the frames' left at the bottom."""
    right, down, ahead = _sweep_axes([np.asarray(r, np.float64) for r in rotations])
    side = np.stack([down, -right, ahead])
    return [(side @ np.asarray(r, np.float64)).astype(np.float32) for r in rotations]


def span_of(cameras, sizes: list[tuple[int, int]], warp_scale: float = 0.0) -> tuple[float, float]:
    """How much of the view the fitted frames cover, in degrees (across,
    down): the spread of the directions they point in, plus one frame. (Not
    measured on the sphere's map, where a frame looking down at the ground
    spreads across every longitude.)"""
    yaws, pitches, half_w, half_h = [], [], [], []
    for cam, (w, h) in zip(cameras, sizes):
        axis = np.asarray(cam.R, np.float64)[:, 2]          # where the frame's centre looks
        yaws.append(np.arctan2(axis[0], axis[2]))
        pitches.append(np.arcsin(np.clip(axis[1] / np.linalg.norm(axis), -1, 1)))
        half_w.append(np.arctan(w / 2 / cam.focal))
        half_h.append(np.arctan(h / 2 / cam.focal))
    # The shortest arc round the circle holding every yaw: all of it but the widest gap.
    order = np.sort(np.mod(yaws, 2 * np.pi))
    gaps = np.diff(np.concatenate([order, order[:1] + 2 * np.pi]))
    across = 2 * np.pi - gaps.max() + 2 * max(half_w)
    down = max(pitches) - min(pitches) + 2 * max(half_h)
    return float(np.degrees(across)), float(np.degrees(down))


def _largest_rectangle(mask: np.ndarray) -> tuple[int, int, int, int]:
    """(x, y, w, h) of the largest axis-aligned rectangle of True in ``mask``."""
    h, w = mask.shape
    heights = np.zeros(w, np.int32)
    best = (0, 0, 0, 0)
    best_area = 0
    for y in range(h):
        heights = np.where(mask[y], heights + 1, 0)
        stack: list[int] = []
        for x in range(w + 1):
            cur = heights[x] if x < w else 0
            while stack and heights[stack[-1]] >= cur:
                top = stack.pop()
                height = heights[top]
                left = stack[-1] + 1 if stack else 0
                area = height * (x - left)
                if area > best_area:
                    best_area = area
                    best = (left, y - height + 1, x - left, int(height))
            stack.append(x)
    return best


def crop_box(covered: np.ndarray, step: int = 8) -> tuple[int, int, int, int]:
    """The largest rectangle inside ``covered`` (found on a copy ``step`` times
    smaller, then pulled in by a cell so it never takes in an edge)."""
    import cv2

    h, w = covered.shape
    small = cv2.resize(covered.astype(np.uint8), (max(1, w // step), max(1, h // step)),
                       interpolation=cv2.INTER_AREA) > 0
    small = cv2.erode(small.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    x, y, bw, bh = _largest_rectangle(small)
    if bw == 0 or bh == 0:
        return 0, 0, w, h
    return x * step, y * step, min(w - x * step, bw * step), min(h - y * step, bh * step)


def compose(paths: list[Path], the_fit: Fit, gains: list[float], projection: str = "spherical",
            crop: bool = True, decoder: Callable[[Path], np.ndarray] = decode_full,
            progress: Optional[Callable[[str], None]] = None) -> dict:
    """The full-size linear panorama of the fitted frames ``paths`` (the ones
    ``the_fit.used`` names), each multiplied by its gain. Answers ``{"rgb",
    "size", "crop"}``: the picture, its size before cropping and the crop (both
    as laid: on its side when the sweep went up or down)."""
    import cv2

    say = progress or (lambda _m: None)
    warper = cv2.PyRotationWarper(projection, the_fit.warp_scale)
    rois = []
    for cam, size in zip(the_fit.cameras, the_fit.full_sizes):
        rois.append(warper.warpRoi(size, cam.K().astype(np.float32), cam.R))
    x0 = min(r[0] for r in rois); y0 = min(r[1] for r in rois)
    x1 = max(r[0] + r[2] for r in rois); y1 = max(r[1] + r[3] for r in rois)
    width, height = x1 - x0, y1 - y0
    canvas = np.zeros((height, width, 3), np.float32)
    total = np.zeros((height, width), np.float32)

    for n, (path, cam, seam, gain) in enumerate(zip(paths, the_fit.cameras, the_fit.seam_masks, gains)):
        say(f"laying frame {n + 1} of {len(paths)}")
        rgb = decoder(path)
        if gain != 1.0:
            rgb *= np.float32(gain)
        k = cam.K().astype(np.float32)
        corner, img_w = warper.warp(rgb, k, cam.R, cv2.INTER_LINEAR, cv2.BORDER_REFLECT)
        del rgb
        _, valid = warper.warp(np.full((the_fit.full_sizes[n][1], the_fit.full_sizes[n][0]), 255, np.uint8),
                               k, cam.R, cv2.INTER_NEAREST, cv2.BORDER_CONSTANT)
        hh, ww = valid.shape
        # The seam's share, feathered, worked out a quarter size and brought up.
        feather = FEATHER * max(the_fit.full_sizes[n]) / 4
        qw, qh = max(1, ww // 4), max(1, hh // 4)
        share = cv2.resize(seam, (qw, qh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        share = cv2.GaussianBlur(share, (0, 0), max(feather, 0.5))
        share = cv2.resize(share, (ww, hh), interpolation=cv2.INTER_LINEAR)
        # Never past the frame's own edge (where the warp reflected).
        inside = cv2.erode(valid, np.ones((5, 5), np.uint8)).astype(np.float32) / 255
        weight = share * inside + 1e-6 * inside
        cx, cy = corner[0] - x0, corner[1] - y0
        canvas[cy:cy + hh, cx:cx + ww] += img_w * weight[..., None]
        total[cy:cy + hh, cx:cx + ww] += weight
        del img_w, weight, share, inside, valid

    covered = total > 1e-7
    np.divide(canvas, np.maximum(total, 1e-12)[..., None], out=canvas)
    canvas[~covered] = 0
    box = (0, 0, width, height)
    if crop:
        box = crop_box(covered)
        x, y, w, h = box
        canvas = canvas[y:y + h, x:x + w]
    if the_fit.turned:
        canvas = np.rot90(canvas, -1)
    canvas = np.ascontiguousarray(canvas)
    return {"rgb": canvas, "size": (width, height), "crop": box, "origin": (int(x0), int(y0)),
            "scale": float(the_fit.warp_scale)}


def stitch(paths: list[Path], evs: Optional[list[Optional[float]]] = None, projection: str = "spherical",
           crop: bool = True, progress: Optional[Callable[[str], None]] = None, lens: bool = True,
           decode_small=decode_small, decode_full=decode_full) -> dict:
    """Stitch the RAW frames ``paths``. ``evs``: each frame's exposure (see
    sets.exposure_value), to even out a sweep shot in an automatic mode.
    ``lens``: correct each frame's lens first (see lens_correction).
    ``projection``: a name of PROJECTIONS (or OpenCV's own).
    Answers ``{"rgb", "used", "dropped", "size", "crop", "lens", "geometry"}``;
    ``geometry`` is where the picture lies on its projection (see planet)."""
    say = progress or (lambda _m: None)
    named = next((k for k, v in PROJECTIONS.items() if projection in (k, v)), projection)
    projection = PROJECTIONS.get(projection, projection)
    smalls, sizes = [], []
    for n, path in enumerate(paths):
        say(f"reading frame {n + 1} of {len(paths)}")
        small = decode_small(path)
        smalls.append(small)
        sizes.append((small.shape[1] * 2, small.shape[0] * 2))
    correct = None
    if lens:
        say("measuring the lens")
        mid = len(paths) // 2
        correct = lens_correction(paths[mid], smalls[mid])
    if correct is not None:
        smalls = [correct(s) for s in smalls]
    say("fitting the frames together")
    the_fit = fit(smalls, sizes, projection)
    del smalls
    used = the_fit.used
    known = [evs[i] if evs else None for i in used]
    ref = next((e for e in known if e is not None), None)
    gains = [2.0 ** (ref - e) if (ref is not None and e is not None) else 1.0 for e in known]

    # The full decode can differ from twice the half-size one by a pixel or
    # two; the cameras are scaled to the true size of the first frame.
    def full(path):
        rgb = decode_full(path)
        return correct(rgb) if correct is not None else rgb

    first = full(paths[used[0]])
    true = (first.shape[1], first.shape[0])
    ratio = true[0] / sizes[used[0]][0]
    if abs(ratio - 1) > 1e-6:
        for cam in the_fit.cameras:
            cam.focal *= ratio; cam.ppx *= ratio; cam.ppy *= ratio
        the_fit.warp_scale *= ratio
    # Each frame its own size: a hand-made set can mix upright frames and ones
    # on their side.
    def scaled(by: float) -> list[tuple[int, int]]:
        return [(round(sizes[i][0] * by), round(sizes[i][1] * by)) for i in used]

    the_fit.full_sizes = scaled(ratio)

    # Too big a picture: every frame laid smaller, by the same factor.
    shrink = min(1.0, (MAX_PIXELS / canvas_pixels(the_fit, projection)) ** 0.5)
    if shrink < 1.0:
        for cam in the_fit.cameras:
            cam.focal *= shrink; cam.ppx *= shrink; cam.ppy *= shrink
        the_fit.warp_scale *= shrink
        the_fit.full_sizes = scaled(ratio * shrink)
    wanted = {paths[i]: size for i, size in zip(used, the_fit.full_sizes)}

    def sized(rgb, path):
        size = wanted[path]
        if rgb.shape[1] == size[0] and rgb.shape[0] == size[1]:
            return rgb
        import cv2
        return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)

    cache = {paths[used[0]]: sized(first, paths[used[0]])}
    del first

    def cached(path):
        return cache.pop(path) if path in cache else sized(full(path), path)

    out = compose([paths[i] for i in used], the_fit, gains, projection, crop, cached, say)
    out["used"] = used
    out["dropped"] = [i for i in range(len(paths)) if i not in used]
    out["lens"] = correct is not None
    out["shrink"] = shrink
    out["geometry"] = {"projection": named, "scale": float(out["scale"]),
                       "origin": [int(v) for v in out["origin"]], "size": [int(v) for v in out["size"]],
                       "crop": [int(v) for v in out["crop"]]}
    if the_fit.turned:
        out["geometry"]["turned"] = True
    return out


def canvas_pixels(the_fit: Fit, projection: str = "spherical") -> int:
    """How many pixels the fitted frames would be laid on."""
    import cv2

    warper = cv2.PyRotationWarper(projection, the_fit.warp_scale)
    rois = [warper.warpRoi(size, cam.K().astype(np.float32), cam.R)
            for cam, size in zip(the_fit.cameras, the_fit.full_sizes)]
    x0 = min(r[0] for r in rois); y0 = min(r[1] for r in rois)
    x1 = max(r[0] + r[2] for r in rois); y1 = max(r[1] + r[3] for r in rois)
    return int((x1 - x0) * (y1 - y0))


# ── Little planets ───────────────────────────────────────────────────

# The largest little planet made, a side: a full circle of twenty frames makes
# a panorama of 25,000 pixels across, whose planet at full detail would be
# 14,000 square.
PLANET_MAX = 8000
# Where the horizon falls, as a share of the planet's half-width.
PLANET_SIZE = 0.6


def closes_circle(geometry: Optional[dict]) -> bool:
    """Whether a panorama laid out as ``geometry`` (stitch's) goes all the way
    round on a sphere and takes in the horizon: what a little planet needs."""
    if not geometry or geometry.get("projection") != "spherical" or geometry.get("turned"):
        return False
    scale = geometry["scale"]
    width, _ = geometry["size"]
    _, cy, cw, ch = geometry["crop"]
    top = (cy + geometry["origin"][1]) / scale            # from straight up, radians
    bottom = (cy + ch + geometry["origin"][1]) / scale
    return width >= 0.99 * 2 * np.pi * scale and cw >= 0.98 * width and top < np.pi / 2 < bottom


def planet(img: np.ndarray, geometry: dict, size: float = PLANET_SIZE, turn: float = 0.0,
           side: Optional[int] = None) -> np.ndarray:
    """A full-circle panorama ``img`` (as stitched, cropped, at any scale:
    the file itself or a small copy) drawn as a little planet, ``side``
    pixels square: the ground seen from straight above, at the centre; the
    horizon a ring ``size`` of the half-width out; the sky to the corners.

    What the sweep did not take in, the ground under the photographer's feet
    and the sky overhead, is left out rather than drawn black: the lowest
    ground shot is stretched to meet in the centre, and the corners reach the
    highest sky shot. ``turn`` (degrees) turns the planet: at 0 the middle of
    the panorama is at the bottom."""
    import cv2

    if not closes_circle(geometry):
        raise ValueError("Only a full circle stitched on a sphere makes a little planet")
    scale = geometry["scale"]
    _, cy, cw, ch = geometry["crop"]
    oy = geometry["origin"][1]
    h, w = img.shape[:2]
    ky = h / ch
    # The angles from straight down that the picture's bottom and top rows saw.
    lowest = np.pi - (cy + ch + oy) / scale
    highest = np.pi - (cy + oy) / scale
    side = side or min(PLANET_MAX, max(64, round(w / (np.pi * size))))
    centre = (side - 1) / 2
    # Radius as a share of the corner's: 0 at the centre, 1 at a corner.
    horizon = size / np.sqrt(2)
    want = (np.pi / 2 - lowest) / (highest - lowest)
    shape = _planet_shape(horizon, want)

    out = np.empty((side, side) + img.shape[2:], img.dtype)
    step = 512
    xs = np.arange(side, dtype=np.float32) - centre
    for y in range(0, side, step):
        ys = np.arange(y, min(side, y + step), dtype=np.float32)[:, None] - centre
        dx, dy = np.broadcast_to(xs, (len(ys), side)), np.broadcast_to(ys, (len(ys), side))
        t = np.hypot(dx, dy) / (centre * np.sqrt(2))
        alpha = lowest + (highest - lowest) * shape(t)
        lam = (np.arctan2(dx, dy) + np.pi + np.radians(turn)) % (2 * np.pi)
        map_x = (lam / (2 * np.pi) * w).astype(np.float32)
        # Clamped to the picture: the wrap that joins the circle's two ends
        # side to side must not join its top to its bottom.
        map_y = np.clip(((np.pi - alpha) * scale - oy - cy) * ky, 0, h - 1).astype(np.float32)
        out[y:y + len(ys)] = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return out


def _planet_shape(horizon: float, want: float):
    """How far out from the centre each angle lands: a curve from 0 at the
    centre to 1 at the corners passing through ``want`` at ``horizon``. Close
    to a true (stereographic) planet when it can be: the sky spreads out
    towards the corners, as it does seen through a fisheye looking down."""
    if not 0 < want < 1:
        raise ValueError("The panorama does not take in the horizon")
    if want <= horizon:
        # The ground takes little of what was shot: a power curve, slow at first.
        p = np.log(want) / np.log(horizon)
        return lambda t: np.clip(t, 0, 1) ** p
    lo, hi = 1e-4, 1e4
    for _ in range(100):
        k = (lo * hi) ** 0.5
        if np.arctan(horizon * k) / np.arctan(k) < want:
            lo = k
        else:
            hi = k
    return lambda t: np.arctan(np.clip(t, 0, 1) * k) / np.arctan(k)
