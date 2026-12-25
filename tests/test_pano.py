"""Stitched panoramas of sweeps: the stitch itself (adjust/pano.py) and the
stitched file's place in its set (catalog/pano_stitch.py, catalog/sets.py)."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from adjust import pano
from catalog import hdr_merge, pano_stitch, sets
from catalog.database import PhotoRecord

from test_sets import FOLDER, _catalog


# ── A synthetic sweep ────────────────────────────────────────────────

def _world(height=900, width=1800, seed=3):
    """The whole sphere around the camera, as an equirectangular linear
    picture with detail at several sizes (something to match on)."""
    import cv2

    rng = np.random.default_rng(seed)
    stops = np.zeros((height, width), np.float32)
    for sigma in (1.5, 4, 12):
        noise = rng.standard_normal((height, width)).astype(np.float32)
        stops += cv2.GaussianBlur(noise, (0, 0), sigma) * sigma
    stops = (stops - stops.mean()) / stops.std()
    luma = 2.0 ** (stops * 0.7 - 2)
    return (luma[..., None] * np.float32([1.0, 0.92, 0.8])).astype(np.float32)


def _shoot(world, yaw_deg, pitch_deg=0.0, size=(480, 360), focal=420.0):
    """What a pinhole camera turned by ``yaw``/``pitch`` sees of ``world``."""
    import cv2

    w, h = size
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32) - w / 2, np.arange(h, dtype=np.float32) - h / 2)
    rays = np.stack([xs / focal, ys / focal, np.ones_like(xs)], axis=-1)
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]], np.float32)
    ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]], np.float32)
    rays = rays @ (ry @ rx).T
    lon = np.arctan2(rays[..., 0], rays[..., 2])
    lat = np.arctan2(rays[..., 1], np.hypot(rays[..., 0], rays[..., 2]))
    wh, ww = world.shape[:2]
    map_x = ((lon / (2 * np.pi) + 0.5) * ww).astype(np.float32)
    map_y = ((lat / np.pi + 0.5) * wh).astype(np.float32)
    return cv2.remap(world, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _sweep(yaws, pitches=None, gains=None):
    """Frames of the world, by path name, and decoders that hand them out at
    full size (as the 'RAW') and at half size (for matching)."""
    import cv2

    world = _world()
    pitches = pitches or [0.0] * len(yaws)
    gains = gains or [1.0] * len(yaws)
    # Each frame with its own sensor noise, as a camera's are: frames cut from
    # one clean picture match so well that OpenCV takes them for duplicates.
    rng = np.random.default_rng(7)
    frames = {}
    for i, (y, p, g) in enumerate(zip(yaws, pitches, gains)):
        img = _shoot(world, y, p) * g
        img = img + rng.normal(0, 0.03, img.shape).astype(np.float32) * np.sqrt(img)
        frames[f"F{i}.CR3"] = np.clip(img, 0, 1).astype(np.float32)

    def full(path):
        return frames[Path(path).name].copy()

    def small(path):
        img = frames[Path(path).name]
        return cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return [Path(n) for n in frames], full, small


def _stitch(paths, full, small, **kw):
    return pano.stitch(paths, decode_small=small, decode_full=full, lens=False, **kw)


class TestStitch:
    def test_a_sweep_becomes_one_wide_picture(self):
        paths, full, small = _sweep([-60, -30, 0, 30, 60])
        out = _stitch(paths, full, small)
        assert out["used"] == [0, 1, 2, 3, 4] and out["dropped"] == []
        h, w = out["rgb"].shape[:2]
        assert w > 2.5 * 480                                # about 160 degrees of a 65-degree frame
        assert h > 0.7 * 360
        assert out["rgb"].dtype == np.float32

    def test_cropped_to_where_every_pixel_was_seen(self):
        paths, full, small = _sweep([-30, 0, 30])
        out = _stitch(paths, full, small)
        assert (out["rgb"].max(axis=2) > 0).all()

    def test_left_uncropped_on_request(self):
        paths, full, small = _sweep([-30, 0, 30])
        out = _stitch(paths, full, small, crop=False)
        h, w = out["rgb"].shape[:2]
        assert (w, h) == tuple(out["size"]) and out["crop"] == (0, 0, w, h)

    def test_the_light_is_kept(self):
        paths, full, small = _sweep([-30, 0, 30])
        out = _stitch(paths, full, small)
        middle = full(paths[1])
        ratio = np.median(out["rgb"][..., 1]) / np.median(middle[..., 1])
        assert ratio == pytest.approx(1.0, rel=0.08)

    def test_a_frame_shot_brighter_is_brought_to_the_others(self):
        # Shot in an automatic mode: the last frame took in a stop more light.
        paths, full, small = _sweep([-30, 0, 30], gains=[1.0, 1.0, 2.0])
        out = _stitch(paths, full, small, evs=[10.0, 10.0, 11.0])
        rgb = out["rgb"][..., 1]
        w = rgb.shape[1]
        left, right = np.median(rgb[:, : w // 4]), np.median(rgb[:, -w // 4:])
        assert right / left == pytest.approx(1.0, rel=0.15)

    def test_two_rows(self):
        yaws = [-30, 0, 30, -30, 0, 30]
        pitches = [-20, -20, -20, 20, 20, 20]
        paths, full, small = _sweep(yaws, pitches)
        out = _stitch(paths, full, small)
        assert len(out["used"]) == 6
        h, w = out["rgb"].shape[:2]
        assert h > 1.3 * 360 * 0.8                           # taller than one row

    def test_frames_that_do_not_overlap_are_refused(self):
        paths, full, small = _sweep([-120, 0, 120])
        with pytest.raises(ValueError):
            _stitch(paths, full, small)

    def test_a_frame_that_does_not_fit_is_left_out(self):
        paths, full, small = _sweep([-30, 0, 30, 175])
        out = _stitch(paths, full, small)
        assert out["used"] == [0, 1, 2] and out["dropped"] == [3]

    def test_too_big_a_picture_is_laid_smaller(self, monkeypatch):
        paths, full, small = _sweep([-30, 0, 30])
        monkeypatch.setattr(pano, "MAX_PIXELS", 200_000)
        out = _stitch(paths, full, small, crop=False)
        w, h = out["size"]
        assert w * h <= 200_000 * 1.05 and out["shrink"] < 1.0


class TestCrop:
    def test_the_largest_rectangle(self):
        mask = np.zeros((6, 8), bool)
        mask[1:5, 2:7] = True
        mask[0, 0] = True
        assert pano._largest_rectangle(mask) == (2, 1, 5, 4)

    def test_a_crop_never_takes_in_an_edge(self):
        covered = np.zeros((400, 800), bool)
        covered[40:360, 0:800] = True
        covered[0:40, 100:300] = True            # a tab sticking out above
        x, y, w, h = pano.crop_box(covered)
        assert covered[y:y + h, x:x + w].all()
        assert w > 700 and h > 280


# ── The file ─────────────────────────────────────────────────────────

class TestTiffWriter:
    def test_many_strips_read_back_exactly(self):
        import cv2

        rgb = (np.random.default_rng(1).random((700, 900, 3)) * 5).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "F0-PANO.tif"
            hdr_merge.write_tiff(path, rgb)
            back = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[..., ::-1]
        assert np.array_equal(back, hdr_merge._half_precision(rgb))

    def test_the_predictor_is_the_floating_point_one(self):
        # One row of two pixels, by hand: bytes regrouped most significant
        # first, then each less the one three before it.
        block = np.float32([[[1.0, 2.0, -1.0], [1.5, 0.0, 3.0]]])
        out = np.frombuffer(hdr_merge._float_predict(block), np.uint8)
        planes = block.astype(">f4").view(np.uint8).reshape(6, 4).T.reshape(-1)
        expect = planes.copy()
        expect[3:] -= planes[:-3]
        assert np.array_equal(out, expect)


# ── Its place in its set ─────────────────────────────────────────────

NAMES = [f"F{i}.CR3" for i in range(5)]
STITCHED = f"{FOLDER}/F0-PANO.tif"


def _pano_set(tmp):
    cat = _catalog(tmp, NAMES)
    made = sets.make_set(cat.db, [f"{FOLDER}/{n}" for n in NAMES], "pano")
    return cat, made["id"]


class TestInItsSet:
    def _stitched(self, tmp):
        cat, set_id = _pano_set(tmp)
        (Path(cat.library_root) / STITCHED).write_bytes(b"x")
        cat.db.upsert_photo(PhotoRecord(filepath=STITCHED, filename="F0-PANO.tif", folder=FOLDER,
                                        extension=".tif", file_size=1, camera="GR II"))
        sets.attach_merge(cat.db, set_id, STITCHED)
        return cat, set_id

    def test_the_panorama_is_the_cover_and_says_so(self):
        with tempfile.TemporaryDirectory() as d:
            cat, _ = self._stitched(Path(d))
            info = sets.sets_in_folder(cat.db, FOLDER)[STITCHED]
            assert info["cover"] and info["merged"] and info["value"] == "stitched" and info["size"] == 5

    def test_it_borrows_the_look_of_the_middle_frame(self):
        with tempfile.TemporaryDirectory() as d:
            cat, _ = self._stitched(Path(d))
            assert sets.merge_source(cat.db, STITCHED) == f"{FOLDER}/F2.CR3"

    def test_a_scan_does_not_take_it_for_a_frame(self):
        with tempfile.TemporaryDirectory() as d:
            cat, _ = self._stitched(Path(d))
            assert STITCHED in sets._merges(cat.db, FOLDER)


class TestStitchSet:
    def test_only_a_pano_set_is_stitched(self):
        with tempfile.TemporaryDirectory() as d:
            cat = _catalog(Path(d), NAMES)
            made = sets.make_set(cat.db, [f"{FOLDER}/{n}" for n in NAMES], "other")
            with pytest.raises(ValueError):
                pano_stitch.stitch_set(cat, made["id"], [".cr3", ".tif"])

    def test_a_sweep_is_stitched_beside_its_first_frame(self, monkeypatch):
        rgb = (np.random.default_rng(2).random((60, 200, 3))).astype(np.float32)
        seen = {}

        def fake_stitch(paths, evs, crop=True, progress=None):
            seen["paths"] = [p.name for p in paths]
            return {"rgb": rgb.copy(), "used": list(range(len(paths) - 1)), "dropped": [len(paths) - 1],
                    "size": (200, 60), "crop": (0, 0, 200, 60), "lens": False, "shrink": 1.0}
        monkeypatch.setattr(pano, "stitch", fake_stitch)
        monkeypatch.setattr(hdr_merge, "copy_metadata", lambda src, dst: None)
        monkeypatch.setattr(sets, "exposure_value", lambda entry: None)
        import thumbnails.extract as extract
        monkeypatch.setattr(extract, "_batch_extract_exif", lambda paths, tags: {})
        with tempfile.TemporaryDirectory() as d:
            cat, set_id = _pano_set(Path(d))
            cat.db.set_rating(f"{FOLDER}/F2.CR3", 3)
            out = pano_stitch.stitch_set(cat, set_id, [".cr3", ".tif"])
            assert seen["paths"] == NAMES
            assert out["filepath"] == STITCHED and out["used"] == 4
            assert out["dropped"] == [f"{FOLDER}/F4.CR3"]
            assert (Path(cat.library_root) / STITCHED).exists()
            assert sets.get_set(cat.db, set_id)["merged"] == STITCHED
            assert cat.db.get_photo(STITCHED).rating == 3
