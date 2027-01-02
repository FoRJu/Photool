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


class TestUpAndDown:
    """A sweep that tilts up rather than turning sideways."""

    def test_it_becomes_a_tall_picture_the_right_way_up(self):
        import cv2

        pitches = [0.0, 20.0, 40.0, 60.0]
        paths, full, small = _sweep([0.0] * 4, pitches)
        out = _stitch(paths, full, small)
        h, w = out["rgb"].shape[:2]
        assert out["used"] == [0, 1, 2, 3] and out["geometry"]["turned"]
        assert h > 1.8 * w and w > 0.75 * 480
        # Frame 0 and frame 3 are found at opposite ends, upright and not mirrored.
        where = []
        shown = np.clip(out["rgb"], 0, 1).astype(np.float32)
        for name in (paths[0], paths[-1]):
            patch = np.clip(full(name), 0, 1)[140:220, 200:280]
            score = cv2.matchTemplate(shown, patch, cv2.TM_CCOEFF_NORMED)
            _, best, _, at = cv2.minMaxLoc(score)
            assert best > 0.8
            where.append(at[1])
        tops = _shoot_pitch_sign()
        assert (where[1] - where[0]) * tops > h * 0.4

    def test_straight_up_and_over(self):
        # Past straight up, where an upright sphere has its pole.
        paths, full, small = _sweep([0.0] * 6, [-20.0, -40.0, -60.0, -80.0, -100.0, -115.0])
        out = _stitch(paths, full, small)
        h, w = out["rgb"].shape[:2]
        assert len(out["used"]) == 6 and h > 2 * w and w > 0.75 * 480
        assert not pano.closes_circle(out["geometry"])

    def test_flat_too(self):
        paths, full, small = _sweep([0.0] * 3, [-20.0, 0.0, 20.0])
        out = _stitch(paths, full, small, projection="flat")
        h, w = out["rgb"].shape[:2]
        assert h > 1.2 * w

    def test_too_tall_a_sweep_is_not_laid_flat(self):
        paths, full, small = _sweep([0.0] * 5, [-50.0, -25.0, 0.0, 25.0, 50.0])
        with pytest.raises(ValueError, match="too wide to lay flat"):
            _stitch(paths, full, small, projection="flat")

    def test_a_sweep_sideways_or_in_rows_is_not_turned(self):
        for yaws, pitches in (([-30, 0, 30], None), ([-25, 0, 25, 25, 0, -25], [-12] * 3 + [12] * 3)):
            paths, full, small = _sweep(yaws, pitches)
            assert "turned" not in _stitch(paths, full, small)["geometry"]


def _shoot_pitch_sign():
    """+1 when a larger pitch in _shoot looks further down the world, -1 when up."""
    world = np.zeros((180, 360, 3), np.float32)
    world[90:] = 1.0                                         # below the horizon
    return 1 if _shoot(world, 0, 20).mean() > _shoot(world, 0, -20).mean() else -1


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

        def fake_stitch(paths, evs, projection="spherical", crop=True, progress=None):
            seen["paths"] = [p.name for p in paths]
            return {"rgb": rgb.copy(), "used": list(range(len(paths) - 1)), "dropped": [len(paths) - 1],
                    "size": (200, 60), "crop": (0, 0, 200, 60), "lens": False, "shrink": 1.0,
                    "geometry": {"projection": projection, "scale": 100.0, "origin": [-100, 50],
                                 "size": [200, 60], "crop": [0, 0, 200, 60]}}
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



# ── Projections ──────────────────────────────────────────────────────

class TestProjections:
    def test_laid_flat_straight_lines_stay_straight(self):
        paths, full, small = _sweep([-30, 0, 30])
        out = _stitch(paths, full, small, projection="flat")
        assert out["geometry"]["projection"] == "flat"
        assert (out["rgb"].max(axis=2) > 0).all()

    def test_a_cylinder_and_a_sphere_both_hold_a_wide_sweep(self):
        paths, full, small = _sweep([-60, -30, 0, 30, 60])
        for name in ("cylindrical", "spherical"):
            out = _stitch(paths, full, small, projection=name)
            assert out["geometry"]["projection"] == name and out["rgb"].shape[1] > 2.5 * 480

    def test_too_wide_a_sweep_is_not_laid_flat(self):
        paths, full, small = _sweep([-60, -30, 0, 30, 60])   # about 185 degrees
        with pytest.raises(ValueError, match="too wide to lay flat"):
            _stitch(paths, full, small, projection="flat")

    def test_the_geometry_says_where_the_picture_lies(self):
        paths, full, small = _sweep([-30, 0, 30])
        out = _stitch(paths, full, small, crop=False)
        g = out["geometry"]
        import json

        assert json.loads(json.dumps(g)) == g                # kept in the catalog as it is
        assert g["size"] == [out["rgb"].shape[1], out["rgb"].shape[0]]
        # On a sphere, about 125 degrees (a 65-degree frame turned 30 each way).
        assert np.degrees(g["size"][0] / g["scale"]) == pytest.approx(125, abs=12)
        assert not pano.closes_circle(g)


# ── Little planets ───────────────────────────────────────────────────

def _circle(width=720, scale=None, top=60.0, bottom=120.0):
    """A full circle's geometry and picture: each column its longitude (red,
    0-1 round the circle), each row the angle it looks from straight up
    (green, in degrees / 180), seen from ``top`` to ``bottom`` degrees."""
    scale = scale or width / (2 * np.pi)
    y0 = round(np.radians(top) * scale)
    height = round(np.radians(bottom) * scale) - y0
    geometry = {"projection": "spherical", "scale": scale, "origin": [-width // 2, y0],
                "size": [width, height], "crop": [0, 0, width, height]}
    cols = (np.arange(width, dtype=np.float32) + 0.5) / width
    rows = np.degrees((np.arange(height, dtype=np.float32) + 0.5 + y0) / scale) / 180
    img = np.zeros((height, width, 3), np.float32)
    img[..., 0] = cols[None, :]
    img[..., 1] = rows[:, None]
    return img, geometry


class TestPlanet:
    def test_a_full_circle_on_a_sphere_makes_a_planet(self):
        _, g = _circle()
        assert pano.closes_circle(g)

    def test_not_a_full_circle(self):
        _, g = _circle()
        g["size"][0] = g["crop"][2] = round(g["size"][0] * 0.8)
        assert not pano.closes_circle(g)

    def test_not_laid_on_a_sphere(self):
        _, g = _circle()
        assert not pano.closes_circle(dict(g, projection="cylindrical"))

    def test_not_taking_in_the_horizon(self):
        _, g = _circle(top=30, bottom=80)
        assert not pano.closes_circle(g)

    def test_the_ground_in_the_middle_and_the_sky_to_the_corners(self):
        img, g = _circle()
        out = pano.planet(img, g, side=301)
        centre, corner = out[150, 150, 1] * 180, out[0, 0, 1] * 180
        assert centre == pytest.approx(120, abs=1.5)      # the lowest ground shot
        assert corner == pytest.approx(60, abs=1.5)       # the highest sky shot

    def test_the_horizon_falls_at_the_size_asked(self):
        img, g = _circle()
        for size in (0.45, 0.6, 0.75):
            out = pano.planet(img, g, size=size, side=401)
            radius = round(size * 200)
            assert out[200 + radius, 200, 1] * 180 == pytest.approx(90, abs=1.5)

    def test_the_middle_of_the_panorama_is_at_the_bottom(self):
        img, g = _circle()
        out = pano.planet(img, g, side=301)
        assert out[290, 150, 0] == pytest.approx(0.5, abs=0.01)

    def test_a_turn_turns_it(self):
        img, g = _circle()
        out = pano.planet(img, g, turn=90, side=301)
        assert out[290, 150, 0] == pytest.approx(0.75, abs=0.01)

    def test_drawn_from_a_smaller_copy_alike(self):
        import cv2

        img, g = _circle(width=1440)
        small = cv2.resize(img, (img.shape[1] // 4, img.shape[0] // 4), interpolation=cv2.INTER_AREA)
        a = pano.planet(img, g, side=201)
        b = pano.planet(small, g, side=201)
        assert np.abs(a[..., 1] - b[..., 1]).mean() < 0.01

    def test_its_size_follows_the_detail_of_the_panorama(self, monkeypatch):
        img, g = _circle(width=720)
        assert pano.planet(img, g, size=0.6).shape[:2] == (round(720 / (np.pi * 0.6)),) * 2
        monkeypatch.setattr(pano, "PLANET_MAX", 100)
        assert pano.planet(img, g).shape[:2] == (100, 100)

    def test_a_panorama_that_is_not_a_circle_is_refused(self):
        img, g = _circle()
        with pytest.raises(ValueError):
            pano.planet(img, dict(g, projection="flat"))

    def test_little_ground_shot_still_fills_the_middle(self):
        # Shot from 30 degrees above the horizon to 5 below: the power curve.
        img, g = _circle(top=60, bottom=95)
        out = pano.planet(img, g, size=0.6, side=301)
        assert out[150, 150, 1] * 180 == pytest.approx(95, abs=1.5)
        assert out[150 + 90, 150, 1] * 180 == pytest.approx(90, abs=1.5)


class TestPlanetInTheLibrary:
    def _stitched(self, tmp, geometry):
        cat, set_id = _pano_set(tmp)
        (Path(cat.library_root) / STITCHED).write_bytes(b"x")
        cat.db.upsert_photo(PhotoRecord(filepath=STITCHED, filename="F0-PANO.tif", folder=FOLDER,
                                        extension=".tif", file_size=1, camera="GR II"))
        sets.attach_merge(cat.db, set_id, STITCHED)
        sets.set_geometry(cat.db, set_id, geometry)
        return cat, set_id

    def test_a_full_circle_offers_a_planet(self):
        with tempfile.TemporaryDirectory() as d:
            cat, _ = self._stitched(Path(d), _circle()[1])
            info = sets.sets_in_folder(cat.db, FOLDER)
            assert info[STITCHED]["planet"] and not info[f"{FOLDER}/F1.CR3"]["planet"]

    def test_the_badge_says_how_it_was_laid_out(self):
        with tempfile.TemporaryDirectory() as d:
            g = dict(_circle()[1], projection="flat")
            cat, _ = self._stitched(Path(d), g)
            info = sets.sets_in_folder(cat.db, FOLDER)[STITCHED]
            assert info["value"] == "stitched flat" and not info["planet"]

    def test_the_planet_takes_the_look_of_the_middle_frame(self):
        with tempfile.TemporaryDirectory() as d:
            cat, _ = self._stitched(Path(d), _circle()[1])
            assert sets.merge_source(cat.db, f"{FOLDER}/F0-PLANET.tif") == f"{FOLDER}/F2.CR3"

    def test_a_scan_does_not_take_the_planet_for_a_frame(self):
        with tempfile.TemporaryDirectory() as d:
            cat, _ = self._stitched(Path(d), _circle()[1])
            planet = f"{FOLDER}/F0-PLANET.tif"
            cat.db.upsert_photo(PhotoRecord(filepath=planet, filename="F0-PLANET.tif", folder=FOLDER,
                                            extension=".tif", file_size=1, camera="GR II"))
            assert planet in sets._merges(cat.db, FOLDER)

    def test_a_planet_is_drawn_and_filed_beside_the_set(self, monkeypatch):
        img, g = _circle()
        from export import scans

        monkeypatch.setattr(scans, "read_linear", lambda path, max_resolution=0: img.copy())
        monkeypatch.setattr(hdr_merge, "copy_metadata", lambda src, dst: None)
        with tempfile.TemporaryDirectory() as d:
            cat, set_id = self._stitched(Path(d), g)
            cat.db.set_rating(f"{FOLDER}/F2.CR3", 4)
            out = pano_stitch.planet_set(cat, set_id, [".cr3", ".tif"], size=0.6)
            planet = f"{FOLDER}/F0-PLANET.tif"
            assert out["filepath"] == planet and out["size"][0] == out["size"][1]
            assert (Path(cat.library_root) / planet).exists()
            assert cat.db.get_photo(planet).rating == 4
            assert planet not in sets.sets_in_folder(cat.db, FOLDER)     # a photo of its own

    def test_no_planet_from_a_sweep_that_is_not_a_circle(self):
        with tempfile.TemporaryDirectory() as d:
            g = _circle()[1]
            g["size"][0] = g["crop"][2] = 300
            cat, set_id = self._stitched(Path(d), g)
            with pytest.raises(ValueError, match="full circle"):
                pano_stitch.planet_set(cat, set_id, [".cr3", ".tif"])

    def test_no_planet_before_the_sweep_is_stitched(self):
        with tempfile.TemporaryDirectory() as d:
            cat, set_id = _pano_set(Path(d))
            with pytest.raises(ValueError, match="Stitch"):
                pano_stitch.planet_set(cat, set_id, [".cr3", ".tif"])

    def test_the_stitch_keeps_its_projection_and_geometry(self, monkeypatch):
        rgb = np.random.default_rng(2).random((60, 200, 3)).astype(np.float32)
        seen = {}

        def fake_stitch(paths, evs, projection="spherical", crop=True, progress=None):
            seen["projection"] = projection
            return {"rgb": rgb.copy(), "used": list(range(len(paths))), "dropped": [], "size": (200, 60),
                    "crop": (0, 0, 200, 60), "lens": False, "shrink": 1.0,
                    "geometry": dict(_circle()[1], projection=projection)}
        monkeypatch.setattr(pano, "stitch", fake_stitch)
        monkeypatch.setattr(hdr_merge, "copy_metadata", lambda src, dst: None)
        monkeypatch.setattr(sets, "exposure_value", lambda entry: None)
        import thumbnails.extract as extract
        monkeypatch.setattr(extract, "_batch_extract_exif", lambda paths, tags: {})
        with tempfile.TemporaryDirectory() as d:
            cat, set_id = _pano_set(Path(d))
            out = pano_stitch.stitch_set(cat, set_id, [".cr3", ".tif"], projection="cylindrical")
            assert seen["projection"] == "cylindrical" and not out["planet"]
            assert sets.geometry_of(cat.db, set_id)["projection"] == "cylindrical"
            with pytest.raises(ValueError, match="projection"):
                pano_stitch.stitch_set(cat, set_id, [".cr3", ".tif"], projection="fisheye")
