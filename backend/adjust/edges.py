"""
A chosen selection brought to the picture's own edges, pixel for pixel.

The models that choose a sky or the people (adjust.segment) see the picture
small, at 320 to 2048 px. They are right about *what* is chosen, not about
exactly *where* its edge runs: a roof line, a lamp's finial or a lock of hair is
a few of their pixels and many of the photograph's. So the edge is drawn again
here, at the frame's own size:

  1. The selection is split three ways: surely in, surely out, and a band
     along its edge where it is unsure. For the sky, also wherever SAM 3's
     "sky" (when it is here) disagrees with SegFormer's: the sky seen through a
     sign's frame, which one of them misses. For people, a wider band over
     their hair, read by the hair parser (adjust.parts).
  2. A matting model decides each pixel of the band from the picture itself:

       sky     ViTMatte-S (hustvl, Apache-2.0, 104 MB), given the three-way
               split, in tiles on the graphics card.
       people  MODNet (Apache-2.0, 26 MB), a portrait model that draws single
               hairs, read on a crop round the people.

     Each decides only inside the band: what is chosen stays what the
     selection's own model chose.
  3. A pixel on the edge is part sky, part roof. Darkened by the sky's share of
     it, its roof part darkens too, and a pale line is left round every roof.
     So what is kept is each edge pixel's share of *light* from the chosen
     side (the two sides' brightness found from their sure neighbours): an
     exposure change of that much changes exactly the sky's part of it.

Worked out once per decoded frame at its own size (at most :data:`EDGE_SIZE`),
and kept on it. Without its model (not fetched yet, no network) a selection is
its model's own, as before.
"""

import contextlib
import contextvars
import hashlib
import logging
import os
import queue
import threading
import weakref
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import numpy as np

from adjust import gpu
from faces.models import ModelSpec, ModelsUnavailable, _download, verify

logger = logging.getLogger(__name__)

MODELS = {
    "vitmatte": ModelSpec(
        name="edges/vitmatte-small-composition-1k.onnx",
        url="https://huggingface.co/Xenova/vitmatte-small-composition-1k/resolve/"
            "6bc1297f6140f055a227b6d2cfe8c093281f35d2/onnx/model.onnx",
        sha256="bf28d2e0be2c073286e88d60ad649d7123da2749a2d99133fd1098d5887e0225",
        size=103885865,
    ),
    "modnet": ModelSpec(
        name="edges/modnet.onnx",
        url="https://huggingface.co/Xenova/modnet/resolve/fa2fa546052fba4c08921230a26cc69a333fca12/onnx/model.onnx",
        sha256="07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9",
        size=25888640,
    ),
}
# The kinds whose edges are drawn again, and the model each one needs.
REFINED = {"sky": "vitmatte", "people": "modnet"}

# The largest picture the edge is drawn at (its longer side): a whole 24 MP frame.
EDGE_SIZE = 6144
# The unsure band each side of a selection's edge, as a share of the longer side.
BAND = 0.008
# Over hair, wider: a loose strand reaches well past the parser's outline.
HAIR_BAND = 0.02
# ViTMatte's tiles, and how much each overlaps the next. The tiles are read only
# where the band is, and blended across the overlap so no seam shows.
TILE = 512
OVERLAP = 96
# A second opinion that leaves more than this much of the frame unsure is not
# asking the same question (a sky seen in a window, the whole crowd), and is not used.
MAX_UNSURE = 0.3
# SAM 3 reads about 1000 px of a whole frame; a larger picture only costs its making.
SAM3_SIZE = 1280
# MODNet reads the people's crop at this size (its longer side, a multiple of 32).
MODNET_SIZE = 1024

_models_dir: Optional[str] = None
_sessions: dict = {}
_failed: dict = {}
_lock = threading.Lock()
gpu.register(_sessions.clear)


def configure(models_dir: str) -> None:
    global _models_dir
    if models_dir != _models_dir:
        _models_dir = models_dir
        gpu.release_all()
        _failed.clear()


def ensure(key: str, download: bool = True) -> Path:
    """A model's file, fetched if it is missing and checked against its hash.
    Raises :class:`ModelsUnavailable` with a reason worth showing."""
    if not _models_dir:
        raise ModelsUnavailable("no models folder is configured")
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        raise ModelsUnavailable("onnxruntime is not installed")
    spec = MODELS[key]
    target = Path(_models_dir) / spec.name
    if verify(target, spec):
        return target
    if not download:
        raise ModelsUnavailable(f"{spec.name} is not in {_models_dir} yet")
    if key in _failed:
        raise ModelsUnavailable(_failed[key])
    try:
        _download(spec, target)
    except ModelsUnavailable as exc:
        _failed[key] = str(exc)
        raise
    return target


def available(key: str) -> bool:
    try:
        ensure(key, download=False)
        return True
    except ModelsUnavailable:
        return False


def _session(key: str):
    """A model, opened when wanted. Not to be kept beyond ``gpu.LOCK`` (see adjust.gpu)."""
    with gpu.LOCK:
        session = _sessions.get(key)
        if session is None:
            import onnxruntime as ort

            path = ensure(key)
            have = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider")
                         if p in have] + ["CPUExecutionProvider"]
            options = ort.SessionOptions()
            options.log_severity_level = 3
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            gpu.make_room()
            session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
            logger.info("[edges] %s loaded on %s", key, session.get_providers()[0])
            _sessions[key] = session
    return session


def _run(key: str, feeds: dict) -> np.ndarray:
    with gpu.LOCK:
        session = _session(key)
        return session.run(None, feeds)[0]


# ── The three-way split ─────────────────────────────────────────────────


def _disk(radius: int) -> np.ndarray:
    import cv2

    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def trimap(rough: np.ndarray, band: int) -> np.ndarray:
    """``rough`` split three ways: 1 surely chosen, 0 surely not, 0.5 unsure, the
    unsure part reaching ``band`` pixels each side of the selection's edge."""
    import cv2

    # Split at the selection's own edge (half chosen), not where its model was
    # sure: a model unsure over half the frame would leave the matting model
    # nothing sure to go by there, and it calls the lot chosen.
    k = _disk(band)
    t = np.full(rough.shape, 0.5, np.float32)
    t[cv2.erode((rough >= 0.5).astype(np.uint8), k) > 0] = 1.0
    t[cv2.erode((rough < 0.5).astype(np.uint8), k) > 0] = 0.0
    return t


def agreed(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Two splits as one: sure only where both are sure of the same thing."""
    return np.where(first == second, first, np.float32(0.5)).astype(np.float32)


def widened(t: np.ndarray, where: np.ndarray, band: int) -> np.ndarray:
    """``t`` unsure also round ``where`` (0..1, a part such as the hair) to
    ``band`` pixels outside it, and inside it short of its middle."""
    import cv2

    part = (where > 0.3).astype(np.uint8)
    if not part.any():
        return t
    outer = cv2.dilate(part, _disk(band)) > 0
    inner = cv2.erode((where > 0.7).astype(np.uint8), _disk(max(1, band // 2))) > 0
    return np.where(outer & ~inner, np.float32(0.5), t).astype(np.float32)


# ── Deciding the band ───────────────────────────────────────────────────


def _ramp(n: int, full: bool) -> np.ndarray:
    """A tile's blending weight along one side: rising over the overlap at each
    end, unless the tile is the whole side."""
    if full:
        return np.ones(n, np.float32)
    r = np.minimum(np.arange(n) + 1, OVERLAP).astype(np.float32) / OVERLAP
    return np.maximum(np.minimum(r, r[::-1]), 1e-3)


def vitmatte(rgb: np.ndarray, t: np.ndarray, run=None) -> np.ndarray:
    """The band of ``t`` decided by ViTMatte over ``rgb`` (display-encoded 0..1),
    0..1 float32 at its size; the sure parts as ``t`` has them. ``run`` takes
    the model's input and gives its output (the model on the card by default)."""
    run = run or (lambda x: _run("vitmatte", {"pixel_values": x}))
    h, w = t.shape
    unsure = t == 0.5
    if not unsure.any():
        return t.copy()
    acc = np.zeros((h, w), np.float32)
    total = np.zeros((h, w), np.float32)
    step = TILE - OVERLAP
    for y in range(0, max(1, h - OVERLAP), step):
        for x in range(0, max(1, w - OVERLAP), step):
            y0, x0 = min(y, max(0, h - TILE)), min(x, max(0, w - TILE))
            y1, x1 = min(h, y0 + TILE), min(w, x0 + TILE)
            if not unsure[y0:y1, x0:x1].any():
                continue
            tile, tt = rgb[y0:y1, x0:x1], t[y0:y1, x0:x1]
            th, tw = tt.shape
            ph, pw = (-th) % 32, (-tw) % 32
            # Trained with the object in front as what is chosen: given the other side.
            x_in = np.concatenate([(tile - 0.5) / 0.5, (1.0 - tt)[..., None]], axis=2).astype(np.float32)
            x_in = np.pad(x_in, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            alpha = 1.0 - run(x_in.transpose(2, 0, 1)[None])[0, 0, :th, :tw]
            weight = np.outer(_ramp(th, th == h), _ramp(tw, tw == w))
            acc[y0:y1, x0:x1] += alpha * weight
            total[y0:y1, x0:x1] += weight
    solved = np.where(total > 0, acc / np.maximum(total, 1e-6), t)
    return np.clip(np.where(unsure, solved, t), 0.0, 1.0).astype(np.float32)


def modnet(rgb: np.ndarray, t: np.ndarray, run=None) -> np.ndarray:
    """The band of ``t`` decided by MODNet over ``rgb`` (display-encoded 0..1),
    read on a crop round everything chosen or unsure."""
    import cv2

    run = run or (lambda x: _run("modnet", {"input": x}))
    h, w = t.shape
    unsure = t == 0.5
    if not unsure.any():
        return t.copy()
    ys, xs = np.nonzero(t > 0)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = rgb[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    s = MODNET_SIZE / max(ch, cw)
    rh, rw = max(32, round(ch * s / 32) * 32), max(32, round(cw * s / 32) * 32)
    x_in = (cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC) - 0.5) / 0.5
    alpha = run(x_in.transpose(2, 0, 1)[None].astype(np.float32))[0, 0]
    alpha = np.clip(cv2.resize(alpha.astype(np.float32), (cw, ch), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
    out = t.copy()
    band = unsure[y0:y1, x0:x1]
    out[y0:y1, x0:x1][band] = alpha[band]
    return out


# ── Each pixel's share of light ─────────────────────────────────────────


def _side_mean(lum: np.ndarray, sure: np.ndarray, sigma: float) -> np.ndarray:
    """The brightness of the sure pixels near each pixel: a blur of them alone.
    Where none are near, a wider one; where none are near that, the pixel's own."""
    import cv2

    out = lum.copy()
    missing = np.ones(lum.shape, bool)
    for s in (sigma, sigma * 4.0):
        num = cv2.GaussianBlur(lum * sure, (0, 0), s)
        den = cv2.GaussianBlur(sure, (0, 0), s)
        found = missing & (den > 1e-3)
        out[found] = num[found] / den[found]
        missing &= ~found
    return out


def light_share(linear: np.ndarray, alpha: np.ndarray, band: int) -> np.ndarray:
    """How much of each pixel's light is from the chosen side, 0..1: ``alpha``
    where it is sure, and on its edge ``alpha`` weighed by the two sides'
    brightness near it (``linear``, the frame in linear light at alpha's size)."""
    unsure = (alpha > 0.01) & (alpha < 0.99)
    if not unsure.any():
        return alpha
    ys, xs = np.nonzero(unsure)
    pad = 6 * band
    y0, y1 = max(0, ys.min() - pad), min(alpha.shape[0], ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(alpha.shape[1], xs.max() + 1 + pad)
    a = alpha[y0:y1, x0:x1]
    lum = linear[y0:y1, x0:x1] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    sigma = max(2.0, band / 2.0)
    chosen = _side_mean(lum, (a > 0.98).astype(np.float32), sigma)
    other = _side_mean(lum, (a < 0.02).astype(np.float32), sigma)
    lit = a * chosen
    share = lit / np.maximum(lit + (1.0 - a) * other, 1e-6)
    out = alpha.copy()
    here = unsure[y0:y1, x0:x1]
    out[y0:y1, x0:x1][here] = np.clip(share[here], 0.0, 1.0)
    return out.astype(np.float32)


# ── A frame's selections ────────────────────────────────────────────────


def picture(frame) -> np.ndarray:
    """The frame at its own size (at most EDGE_SIZE) as a viewer sees it,
    display-encoded 0..1. Made once per frame."""
    kept = frame._mattes.get("_edge_rgb")
    if kept is None:
        from adjust.segment import _small_picture

        rgb8 = _small_picture(frame, EDGE_SIZE)
        kept = frame._mattes["_edge_rgb"] = rgb8.astype(np.float32) / 255.0
    return kept


def _at(matte: np.ndarray, h: int, w: int) -> np.ndarray:
    import cv2

    if matte.shape == (h, w):
        return matte.astype(np.float32)
    return cv2.resize(matte.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def _sam3_sky(frame, h: int, w: int) -> Optional[np.ndarray]:
    """SAM 3's "sky" at (h, w), 0..1, when SAM 3 is here; else ``None``."""
    from adjust import objects
    from adjust.segment import _small_picture

    if not objects.available("sam3"):
        return None
    small = _small_picture(frame, SAM3_SIZE)
    logits, _ = objects.find(small, {"text": "sky", "view": (0.0, 0.0, 1.0, 1.0)}, "sam3")
    if not len(logits):
        return np.zeros((h, w), np.float32)
    logit = _at(logits.max(axis=0), h, w)
    return (1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0)))).astype(np.float32)


def _sky(frame, rough: np.ndarray, rgb: np.ndarray, band: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    rough = _at(rough, h, w)
    try:
        second = _sam3_sky(frame, h, w)
    except Exception as exc:          # a second opinion is not worth losing the first for
        logger.warning("[edges] SAM 3 could not read the sky: %s", exc)
        second = None
    if second is None:
        t = trimap(rough, band)
    else:
        # The edge where the two together put it, and unsure also wherever one
        # is sure of sky and the other sure it is not: the sky through a sign's
        # frame that one of them missed.
        t = trimap((rough + second) / 2.0, band)
        apart = np.abs(trimap(rough, band) - trimap(second, band)) == 1.0
        if apart.mean() <= MAX_UNSURE:
            t[apart] = 0.5
    if (t == 0.5).mean() > MAX_UNSURE:
        # Not an edge but a selection unsure of itself: the matting model would
        # have too little that is sure to go by.
        return np.clip(rough, 0.0, 1.0)
    return vitmatte(rgb, t)


def _people(frame, rough: np.ndarray, rgb: np.ndarray, band: int) -> np.ndarray:
    from adjust import parts

    h, w = rgb.shape[:2]
    t = trimap(_at(rough, h, w), band)
    if parts.available():
        hair = _at(parts.matte(frame, ["hair"]), h, w)
        t = widened(t, hair, max(band, round(max(h, w) * HAIR_BAND)))
    return modnet(rgb, t)


def _linear_at(frame, h: int, w: int) -> np.ndarray:
    import cv2

    rgb = frame.rgb
    if rgb.shape[:2] == (h, w):
        return rgb
    return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)


def _drawn(frame, kind: str, rough: np.ndarray, whole=None) -> np.ndarray:
    """The edge of ``rough`` (``frame``'s selection of ``kind``) drawn on
    ``whole`` (the same photograph, larger; ``frame`` itself by default), as
    each pixel's share of light from the chosen side at whole's size. What is
    read for the selection alone (SAM 3's sky, the hair) is read on ``frame``."""
    import time

    whole = whole if whole is not None else frame
    ensure(REFINED[kind])
    started = time.time()
    try:
        rgb = picture(whole)
        h, w = rgb.shape[:2]
        band = max(4, round(max(h, w) * BAND))
        with _lock:
            alpha = (_sky if kind == "sky" else _people)(frame, rough, rgb, band)
        out = light_share(_linear_at(whole, h, w), alpha, band)
    finally:
        whole._mattes.pop("_edge_rgb", None)     # a whole frame's worth: not kept
    logger.info("[edges] %s edge drawn at %dx%d in %.1f s", kind, w, h, time.time() - started)
    return out


def _edged_at_all(kind: str, rough: np.ndarray) -> bool:
    return kind in REFINED and bool(rough.any()) and rough.min() <= 0.99


def refine(frame, kind: str, rough: np.ndarray) -> np.ndarray:
    """``rough``, the whole frame's selection of ``kind`` as its model chose it,
    with its edge drawn again at the frame's own size, as each pixel's share of
    light from the chosen side. ``rough`` itself when the edge model cannot be
    had or the selection has no edge. Neither kept nor shared: see :func:`edged`."""
    if not _edged_at_all(kind, rough):
        return rough
    try:
        return _drawn(frame, kind, rough)
    except ModelsUnavailable as exc:
        logger.warning("[edges] %s edge kept as chosen: %s", kind, exc)
    except Exception:
        logger.exception("[edges] %s edge could not be drawn; kept as chosen", kind)
    return rough


# ── Each photograph's edge, drawn once at its own size ──────────────────
#
# Drawing an edge at a whole photograph's size costs seconds (7 to 17 for 24 MP),
# so it is done once per photograph and selection, and every smaller frame of it
# (the preview, a draft, a thumbnail, a smaller export) takes it shrunk: a
# pixel of a smaller frame is the average of the whole frame's pixels it covers,
# and so is its share of the chosen side's light. The preview, the thumbnails
# and every export then have the same edge.
#
# Kept on disk beside the catalog (``store_dir``), as a 16-bit picture named by
# the photograph (its file's identity and the correction of its geometry), the
# selection and VERSION, so a changed file or a better way of drawing draws it
# again; and the last few in memory.
#
# The develop view does not wait for it (:func:`impatient`): it is drawn with the
# model's own edge, the edge is drawn in the background, and the view asks again
# (:func:`working`). Everything else waits for it: an export is never drawn with
# the rough edge.

VERSION = 1
KEPT_IN_MEMORY = 3

_store_dir: Optional[Path] = None
_kept: "OrderedDict[str, np.ndarray]" = OrderedDict()
_kept_lock = threading.Lock()
_drawing: dict = {}                 # name -> the lock held while it is drawn
_given_up: set = set()              # names that could not be drawn, this run
_queued: dict = {}                  # name -> the photograph's path, while waiting or drawn
_jobs: "queue.Queue" = queue.Queue()
_worker: Optional[threading.Thread] = None
_rough_frames: list = []            # (weakref to a frame, names it was drawn without)
_patient = contextvars.ContextVar("edges_patient", default=True)


def store(store_dir: Optional[str]) -> None:
    """Where each photograph's edges are kept (a folder beside the catalog)."""
    global _store_dir
    _store_dir = Path(store_dir) if store_dir else None
    with _kept_lock:
        _kept.clear()
    _given_up.clear()


@contextlib.contextmanager
def impatient():
    """Within this, a selection whose edge is not drawn yet is drawn with its
    model's own edge, and its edge is drawn in the background."""
    token = _patient.set(False)
    try:
        yield
    finally:
        _patient.reset(token)


def _photo(source_key) -> tuple:
    """The photograph's own key, under any correction of its geometry."""
    while isinstance(source_key, tuple) and source_key and isinstance(source_key[0], tuple):
        source_key = source_key[0]
    return source_key


def _name(source_key, kind: str) -> str:
    return hashlib.sha1(repr((VERSION, kind, source_key)).encode("utf-8")).hexdigest()


def _path(name: str) -> Optional[Path]:
    return _store_dir / name[:2] / f"{name}.png" if _store_dir else None


def _stored(name: str) -> Optional[np.ndarray]:
    """A kept edge (uint16, at its photograph's size), or ``None``."""
    import cv2

    with _kept_lock:
        found = _kept.get(name)
        if found is not None:
            _kept.move_to_end(name)
            return found
    path = _path(name)
    if path is None or not path.exists():
        return None
    found = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if found is None or found.dtype != np.uint16 or found.ndim != 2:
        return None
    _remember(name, found)
    return found


def _remember(name: str, full: np.ndarray) -> None:
    with _kept_lock:
        _kept[name] = full
        _kept.move_to_end(name)
        while len(_kept) > KEPT_IN_MEMORY:
            _kept.popitem(last=False)


def _keep(name: str, full: np.ndarray) -> None:
    import cv2

    _remember(name, full)
    path = _path(name)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part.png")
        if not cv2.imwrite(str(part), full, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise OSError("not written")
        os.replace(part, path)
    except OSError as exc:
        logger.warning("[edges] could not keep an edge in %s: %s", path.parent, exc)


def _sized(full: np.ndarray, h: int, w: int) -> np.ndarray:
    import cv2

    out = full.astype(np.float32) * np.float32(1.0 / 65535.0)
    if out.shape == (h, w):
        return out
    shrink = h * w < out.shape[0] * out.shape[1]
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)


def _is_whole(frame) -> bool:
    """Whether ``frame`` is as large as its edge is drawn: the photograph at its
    own size, or larger than EDGE_SIZE."""
    return getattr(frame, "scale", 1.0) >= 0.999 or max(frame.rgb.shape[:2]) >= EDGE_SIZE


def _whole_frame(frame):
    """The photograph ``frame`` is a smaller decode of, at its own size (at most
    EDGE_SIZE), its geometry corrected as frame's is; ``None`` when it cannot be
    had as it was (the file changed)."""
    import json

    from adjust.render import LinearFrame, resize_linear
    from export.engine import _load_linear, frame_of

    key = frame.source_key
    base = _photo(key)
    source = Path(base[0])
    rgb = _load_linear(source, EDGE_SIZE)
    if rgb is None:
        return None
    whole = frame_of(source, resize_linear(rgb, EDGE_SIZE))
    if whole.source_key != base:
        return None
    if key != base:
        from adjust.lens import warp

        whole = LinearFrame(warp(whole.rgb, json.loads(key[1])), source_key=key)
    whole.look = frame.look
    return whole


def _draw(name: str, frame, kind: str, rough: np.ndarray) -> Optional[np.ndarray]:
    """The photograph's edge, kept, drawn now if it is not yet (once, however
    many ask); ``None`` when it cannot be drawn."""
    with _kept_lock:
        busy = _drawing.setdefault(name, threading.Lock())
    with busy:
        found = _stored(name)
        if found is not None or name in _given_up:
            return found
        try:
            whole = frame if _is_whole(frame) else _whole_frame(frame)
            if whole is None:
                _given_up.add(name)
                return None
            share = _drawn(frame, kind, rough, whole)
        except ModelsUnavailable as exc:
            logger.warning("[edges] %s edge kept as chosen: %s", kind, exc)
            _given_up.add(name)
            return None
        except Exception:
            logger.exception("[edges] %s edge could not be drawn; kept as chosen", kind)
            _given_up.add(name)
            return None
        full = np.round(np.clip(share, 0.0, 1.0) * 65535.0).astype(np.uint16)
        _keep(name, full)
        return full


def _work() -> None:
    while True:
        name, frame, kind, rough = _jobs.get()
        try:
            _draw(name, frame, kind, rough)
        finally:
            del frame
            _queued.pop(name, None)


def _ask(name: str, frame, kind: str, rough: np.ndarray) -> None:
    """The edge drawn in the background, once."""
    global _worker
    with _kept_lock:
        if name in _queued:
            return
        _queued[name] = str(_photo(frame.source_key)[0])
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_work, name="edges", daemon=True)
            _worker.start()
    _jobs.put((name, frame, kind, rough))


def edged(frame, kind: str, rough: np.ndarray) -> np.ndarray:
    """``rough``, ``frame``'s selection of ``kind`` as its model chose it, with
    the photograph's own edge, at the frame's size. Drawn when it is not kept
    yet, and waited for; except within :func:`impatient`, where until it is
    drawn the frame has ``rough`` (and :func:`settle` puts that right)."""
    if not _edged_at_all(kind, rough):
        return rough
    if getattr(frame, "source_key", None) is None or _store_dir is None:
        return refine(frame, kind, rough)
    h, w = frame.rgb.shape[:2]
    name = _name(frame.source_key, kind)
    found = _stored(name)
    if found is None and name not in _given_up:
        if _patient.get() or _is_whole(frame):
            found = _draw(name, frame, kind, rough)
        else:
            _ask(name, frame, kind, rough)
            with _kept_lock:
                _rough_frames.append((weakref.ref(frame), name))
            return rough
    return rough if found is None else _sized(found, h, w)


def working(source: str) -> bool:
    """Whether an edge of the photograph at ``source`` is being drawn."""
    with _kept_lock:
        return str(source) in _queued.values()


# What a frame keeps that was made from its selections.
_SELECTIONS = ("sky", "people", "faces")


def settle() -> None:
    """Frames drawn with a model's own edge while theirs was being drawn: once it
    is, they forget what they made from it, and the next render has it."""
    with _kept_lock:
        done = [(ref, name) for ref, name in _rough_frames if name not in _queued]
        if not done:
            return
        _rough_frames[:] = [(ref, name) for ref, name in _rough_frames if name in _queued]
    for ref, _ in done:
        frame = ref()
        if frame is None:
            continue
        for key in list(frame._mattes):
            if key in _SELECTIONS or (isinstance(key, tuple) and key and key[0] in _SELECTIONS):
                frame._mattes.pop(key, None)
        frame._mask_weights = {}
        frame._toned = None
