"""
Merging an exposure bracket into one photograph of the whole range of light.

A bracket is the same moment at several exposures: the darkest frame holds the
sky, the brightest the stone in the shade. Each pixel of the merge is taken
from the frames that saw it well, put on one scale of light, so the result
holds the sky and the shade at once, in scene-linear values that go past 1.0
where the scene was brighter than the middle frame could hold. The develop
view then tones it like any other photograph.

The steps, all in linear light:

1. **Decode** each RAW with the camera's white balance, clipping at the sensor's
   white (``highlight_mode=Clip``) so a clipped pixel is known to be clipped
   instead of rebuilt; a pixel at the top in any channel is marked unusable.
2. **Align** each frame to the reference (the middle exposure) on a small copy:
   the frames brought to one exposure, features matched, a homography found.
   A handheld bracket moves a little between frames; without this the edges
   double.
3. **Weigh** each frame per pixel: nothing where it clipped, more where it took
   in more light (a longer exposure has less noise), and nothing where it
   disagrees with the reference beyond noise (a person walking through), so a
   moving subject comes from one frame rather than three ghosts.
4. **Blend** the frames, each scaled to the reference's exposure.

The answer is in the reference frame's geometry and exposure: a pixel the
middle frame exposed well keeps its value, so the merge opens as bright as the
frame the camera metered.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

# A channel at or above this fraction of white is clipped.
CLIP_LEVEL = 0.97
# Below this a frame is trusted fully; between it and CLIP_LEVEL its weight
# falls to nothing, so the hand-over between frames is gradual.
TRUST_LEVEL = 0.80
# How far apart (in stops, after scaling to one exposure) a frame may be from
# the reference before it is taken to show something that moved.
GHOST_STOPS = 0.2
# The blur (pixels, sigma) the frames are compared through, and the margin
# (pixels) left around what moved.
MOTION_BLUR = 2.5
GHOST_MARGIN = 6
# The long side of the copy the frames are aligned on.
ALIGN_SIZE = 1600


@dataclass
class Frame:
    """One decoded frame: linear sRGB, and how close to clipping each pixel came
    (the largest channel, in the camera's own space, as a fraction of white)."""

    rgb: np.ndarray          # (H, W, 3) float32
    peak: np.ndarray         # (H, W) float32
    ev: float                # the light it took in, in stops (sets.exposure_value)


def decode(path: Path, ev: float) -> Frame:
    """A RAW frame in linear sRGB with the camera's white balance, and its
    clipping, at full size and upright."""
    import rawpy

    from export.engine import _srgb_from_camera

    with rawpy.imread(str(path)) as raw:
        matrix = _srgb_from_camera(raw)
        options = dict(use_camera_wb=True, no_auto_bright=True, output_bps=16, gamma=(1, 1),
                       highlight_mode=rawpy.HighlightMode.Clip, adjust_maximum_thr=0.0)
        if matrix is not None:
            options["output_color"] = rawpy.ColorSpace.raw
        cam = raw.postprocess(**options)
    cam = cam.astype(np.float32) * np.float32(1 / 65535)
    peak = cam.max(axis=2)
    rgb = cam if matrix is None else np.clip(cam @ matrix.T, 0.0, None).astype(np.float32)
    return Frame(rgb, peak, ev)


# ── Alignment ────────────────────────────────────────────────────────

def _small(img: np.ndarray, size: int = ALIGN_SIZE) -> tuple[np.ndarray, float]:
    import cv2

    h, w = img.shape[:2]
    scale = min(1.0, size / max(h, w))
    if scale == 1.0:
        return img, 1.0
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA), scale


def _for_matching(rgb: np.ndarray, gain: float) -> np.ndarray:
    """A frame brought to the reference's exposure and drawn as 8-bit grey, so
    the same stone looks the same in every frame of the bracket."""
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32) * gain
    return (np.clip(lum, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def find_shift(ref: np.ndarray, other: np.ndarray) -> Optional[np.ndarray]:
    """The homography taking ``other`` onto ``ref`` (both 8-bit grey, the same
    size), or ``None`` when too few features agree to trust one."""
    import cv2

    detector = cv2.SIFT_create(nfeatures=4000)
    k1, d1 = detector.detectAndCompute(ref, None)
    k2, d2 = detector.detectAndCompute(other, None)
    if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(d2, d1, k=2)
    good = [m for m, *rest in pairs if rest and m.distance < 0.75 * rest[0].distance]
    if len(good) < 20:
        return None
    src = np.float32([k2[m.queryIdx].pt for m in good])
    dst = np.float32([k1[m.trainIdx].pt for m in good])
    h, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
    if h is None or int(inliers.sum()) < 20:
        return None
    return h


def _full_size(h: np.ndarray, scale: float) -> np.ndarray:
    s = np.diag([scale, scale, 1.0])
    return np.linalg.inv(s) @ h @ s


def _warp(img: np.ndarray, h: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    import cv2

    return cv2.warpPerspective(img, h, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ── Merging ──────────────────────────────────────────────────────────

def _trust(peak: np.ndarray) -> np.ndarray:
    """1 where a frame is well below clipping, falling to 0 at the clip."""
    return np.clip((CLIP_LEVEL - peak) / (CLIP_LEVEL - TRUST_LEVEL), 0.0, 1.0).astype(np.float32)


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    import cv2

    return cv2.GaussianBlur(img, (0, 0), sigma)


def _erode(img: np.ndarray, radius: int) -> np.ndarray:
    import cv2

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.erode(img, kernel)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def merge(frames: list[Frame], reference: int, progress: Optional[Callable[[str], None]] = None) -> dict:
    """The frames as one linear picture at the reference frame's exposure and
    geometry. Answers ``{"rgb", "aligned", "shifts"}``: how many frames were
    aligned, and each frame's movement in pixels at full size (0 for the
    reference and for a frame that could not be aligned, which is then used
    where it is, unmoved)."""
    say = progress or (lambda _m: None)
    ref = frames[reference]
    height, width = ref.rgb.shape[:2]
    size = (width, height)

    # 1. Align on small copies, each brought to the reference's exposure.
    ref_small, scale = _small(ref.rgb)
    ref_match = _for_matching(ref_small, 1.0)
    shifts, aligned = [], 0
    for i, f in enumerate(frames):
        if i == reference:
            shifts.append(0.0)
            continue
        say(f"aligning frame {i + 1} of {len(frames)}")
        if f.rgb.shape[:2] != (height, width):
            raise ValueError("the frames of a bracket must be the same size")
        small, _ = _small(f.rgb)
        h = find_shift(ref_match, _for_matching(small, 2.0 ** (ref.ev - f.ev)))
        if h is None:
            shifts.append(0.0)
            continue
        h = _full_size(h, scale)
        corners = np.float32([[0, 0, 1], [width, 0, 1], [0, height, 1], [width, height, 1]])
        moved = corners @ h.T
        moved = moved[:, :2] / moved[:, 2:]
        shifts.append(float(np.abs(moved - corners[:, :2]).max()))
        f.rgb = _warp(f.rgb, h, size)
        # A pixel warped in from outside the frame is no pixel at all.
        f.peak = _warp(f.peak, h, size)
        outside = _warp(np.ones((height, width), np.float32), h, size) < 0.999
        f.peak[outside] = 1.0
        aligned += 1

    # 2. Each frame on the reference's scale of light, and how far to trust it.
    say("weighing the frames")
    darkest = min(range(len(frames)), key=lambda i: frames[i].ev)
    gains = [np.float32(2.0 ** (ref.ev - f.ev)) for f in frames]
    trusts = [_trust(f.peak) for f in frames]

    # What the scene is taken to look like, to find what moved: the reference
    # where it saw well, the darkest frame where the reference clipped. Compared
    # on lightly blurred copies, in every channel, so noise is not taken for
    # motion and a face moving over stone of the same brightness still is.
    t_ref = trusts[reference][..., None]
    scene = ref.rgb * t_ref + frames[darkest].rgb * gains[darkest] * (1 - t_ref)
    scene = np.log2(np.maximum(_blur(scene, MOTION_BLUR), 1e-5))

    total = np.zeros((height, width, 3), np.float32)
    weight_sum = np.zeros((height, width), np.float32)
    for i, f in enumerate(frames):
        say(f"blending frame {i + 1} of {len(frames)}")
        # More light, less noise: a frame's share grows with its exposure.
        w = trusts[i] * np.float32(2.0 ** (f.ev - ref.ev))
        if i != reference:
            here = np.log2(np.maximum(_blur(f.rgb * gains[i], MOTION_BLUR), 1e-5))
            off = np.abs(here - scene).max(axis=2)
            agree = np.exp(-((off / GHOST_STOPS) ** 2)).astype(np.float32)
            # What moved is left out with a margin, then the edge softened, so a
            # moving subject's outline does not show through.
            agree = _blur(_erode(agree, GHOST_MARGIN), GHOST_MARGIN)
            w *= agree
            del here, off, agree
        if i == darkest:
            # Where every frame clipped, the darkest is still the best guess.
            w = np.maximum(w, np.float32(1e-4))
        w = _blur(w, 1.5)
        total += f.rgb * (w * gains[i])[..., None]
        weight_sum += w
    rgb = total / np.maximum(weight_sum, 1e-8)[..., None]
    return {"rgb": rgb.astype(np.float32), "aligned": aligned, "shifts": shifts}
