"""HDR merges of exposure brackets: the merge itself (adjust/hdr.py), the file
it is written to and its place in its set (catalog/hdr_merge.py, catalog/sets.py)."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from adjust import hdr
from catalog import hdr_merge, sets
from catalog.database import PhotoRecord

from test_sets import FOLDER, _READINGS, _catalog, _reader


# ── Synthetic brackets ───────────────────────────────────────────────

def _scene(height=480, width=640, seed=1):
    """A scene-linear picture with detail at several sizes (for alignment) and
    eight stops of range: dark corners, a bright sky in the top third."""
    import cv2

    rng = np.random.default_rng(seed)
    detail = np.zeros((height, width), np.float32)
    for sigma in (2, 6, 18):
        noise = rng.standard_normal((height, width)).astype(np.float32)
        detail += cv2.GaussianBlur(noise, (0, 0), sigma) * sigma
    detail = (detail - detail.mean()) / detail.std()
    stops = detail * 0.8 - 2.5
    stops[: height // 3] += 3.5            # a sky three and a half stops brighter
    luma = 2.0 ** stops
    tint = np.array([1.0, 0.9, 0.8], np.float32)
    return (luma[..., None] * tint).astype(np.float32)


def _frame(scene, ev, ref_ev=0.0, shift=(0, 0), noise=0.0, seed=0):
    """The frame a camera takes of ``scene`` at ``ev`` (the reference at
    ``ref_ev`` takes the scene as it is), moved by ``shift`` pixels and clipped."""
    rgb = scene * np.float32(2.0 ** (ev - ref_ev))
    if shift != (0, 0):
        rgb = np.roll(rgb, shift, axis=(0, 1))
    if noise:
        rng = np.random.default_rng(seed)
        rgb = rgb + rng.normal(0, noise, rgb.shape).astype(np.float32)
    rgb = np.clip(rgb, 0, 1).astype(np.float32)
    return hdr.Frame(rgb=rgb, peak=rgb.max(axis=2), ev=ev)


def _inside(img, margin=40):
    """``img`` without its border (where a moved frame has nothing to give)."""
    return img[margin:-margin, margin:-margin]


class TestMerge:
    def test_the_highlights_come_from_the_darker_frame(self):
        scene = _scene()
        frames = [_frame(scene, -2), _frame(scene, 0), _frame(scene, 2)]
        assert (frames[1].peak >= 1).mean() > 0.05        # the reference clips
        out = hdr.merge(frames, reference=1)["rgb"]
        clipped = _inside(frames[1].peak >= 1)
        truth, got = _inside(scene), _inside(out)
        assert got.max() > 1.5                            # brighter than white: recovered
        err = np.abs(np.log2(np.maximum(got[clipped], 1e-6) / truth[clipped]))
        assert np.median(err) < 0.05

    def test_it_keeps_the_reference_exposure_where_nothing_clips(self):
        scene = _scene() * 0.01                           # dark enough that nothing clips
        frames = [_frame(scene, -1), _frame(scene, 0), _frame(scene, 1)]
        out = hdr.merge(frames, reference=1)["rgb"]
        ratio = _inside(out).mean() / _inside(scene).mean()
        assert ratio == pytest.approx(1.0, rel=0.02)

    def test_the_shadows_are_cleaner_than_in_any_one_frame(self):
        scene = _scene() * 0.2
        frames = [_frame(scene, -2, noise=0.004, seed=1), _frame(scene, 0, noise=0.004, seed=2),
                  _frame(scene, 2, noise=0.004, seed=3)]
        out = hdr.merge(frames, reference=1)["rgb"]
        dark = _inside(scene.max(axis=2) < 0.05)

        def noise(img):
            return np.abs(_inside(img) - _inside(scene))[dark].mean()
        assert noise(out) < 0.6 * noise(frames[1].rgb)

    def test_a_frame_that_moved_is_put_back(self):
        scene = _scene()
        frames = [_frame(scene, -2, shift=(5, -7)), _frame(scene, 0), _frame(scene, 2, shift=(-4, 3))]
        result = hdr.merge(frames, reference=1)
        assert result["aligned"] == 2
        assert result["shifts"][1] == 0.0
        assert result["shifts"][0] == pytest.approx(np.hypot(5, 7), abs=1.5) or \
            result["shifts"][0] == pytest.approx(7, abs=1.5)
        clipped = _inside(frames[1].peak >= 1, 60)
        err = np.abs(np.log2(np.maximum(_inside(result["rgb"], 60)[clipped], 1e-6)
                             / _inside(scene, 60)[clipped]))
        assert np.median(err) < 0.08

    def test_something_that_moved_between_frames_is_left_as_the_reference_has_it(self):
        scene = _scene() * 0.05                           # nothing clips: every frame could be used
        frames = [_frame(scene, -2), _frame(scene, 0), _frame(scene, 2)]
        walker = (slice(300, 380), slice(200, 260))
        bright = frames[2].rgb.copy()
        bright[walker] = 0.9                              # someone walked through the bright frame
        frames[2] = hdr.Frame(rgb=bright, peak=bright.max(axis=2), ev=2)
        out = hdr.merge(frames, reference=1)["rgb"]
        inner = (slice(310, 370), slice(210, 250))
        assert np.abs(np.log2(out[inner] / scene[inner])).max() < 0.15

    def test_frames_of_different_sizes_are_refused(self):
        scene = _scene()
        small = _frame(scene[:400], -2)
        with pytest.raises(ValueError):
            hdr.merge([small, _frame(scene, 0)], reference=1)


# ── The file ─────────────────────────────────────────────────────────

class TestFile:
    def test_written_as_a_float_tiff_the_app_reads_as_linear(self):
        from export import scans

        rgb = _scene(120, 160) * 3
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "R0002-HDR.tif"
            hdr_merge.write_tiff(path, rgb)
            assert path.exists() and not path.with_name(path.name + ".part").exists()
            assert scans.is_scan(path)
            back = scans.read_linear(path)
        assert back is not None and back.shape == rgb.shape
        assert back.max() > 1.0                           # brighter than white survives
        assert np.abs(back / rgb - 1).max() < 6e-4

    def test_kept_at_half_float_precision(self):
        rgb = np.float32([[[1 / 3, 2.71828, 1e-3]]])
        kept = hdr_merge._half_precision(rgb)
        assert np.abs(kept / rgb - 1).max() < 2 ** -hdr_merge.KEEP_BITS
        assert len(np.unique(kept.view(np.uint32) & np.uint32((1 << (23 - hdr_merge.KEEP_BITS)) - 1))) == 1

    def test_a_write_that_fails_leaves_nothing_behind(self, monkeypatch):
        def broken(*a, **k):
            raise RuntimeError("disk full")
        monkeypatch.setattr(hdr_merge, "_tiff_header", broken)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "R0002-HDR.tif"
            with pytest.raises(RuntimeError):
                hdr_merge.write_tiff(path, _scene(20, 30))
            assert list(Path(d).iterdir()) == []


# ── Its place in its set ─────────────────────────────────────────────

MERGE = f"{FOLDER}/R0002-HDR.tif"


def _with_merge(tmp):
    """A scanned folder (two exposure brackets, a style one) with the first
    bracket merged."""
    cat = _catalog(tmp, list(_READINGS))
    sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(_READINGS))
    set_id = sets.sets_in_folder(cat.db, FOLDER)[f"{FOLDER}/R0001.DNG"]["id"]
    (Path(cat.library_root) / MERGE).write_bytes(b"x")
    cat.db.upsert_photo(PhotoRecord(filepath=MERGE, filename="R0002-HDR.tif", folder=FOLDER,
                                    extension=".tif", file_size=1, camera="GR II",
                                    capture_date="2024:06:15 14:40:21"))
    sets.attach_merge(cat.db, set_id, MERGE)
    return cat, set_id


class TestInItsSet:
    def test_the_merge_is_the_cover_and_says_so(self):
        with tempfile.TemporaryDirectory() as d:
            cat, set_id = _with_merge(Path(d))
            info = sets.sets_in_folder(cat.db, FOLDER)
            assert info[MERGE]["cover"] and info[MERGE]["merged"]
            assert info[MERGE]["value"] == "HDR"
            assert info[MERGE]["size"] == 3                # the frames, not the merge
            assert not info[f"{FOLDER}/R0002.DNG"]["cover"]

    def test_the_set_lists_its_frames_and_its_merge_apart(self):
        with tempfile.TemporaryDirectory() as d:
            cat, set_id = _with_merge(Path(d))
            found = sets.get_set(cat.db, set_id)
            assert found["merged"] == MERGE
            assert MERGE not in [m["filepath"] if isinstance(m, dict) else m for m in found["members"]]
            assert [f["filepath"] for f in sets.bracket_frames(cat.db, set_id)] == \
                [f"{FOLDER}/R000{i}.DNG" for i in (1, 2, 3)]

    def test_the_merge_borrows_the_look_of_the_middle_exposure(self):
        with tempfile.TemporaryDirectory() as d:
            cat, _ = _with_merge(Path(d))
            assert sets.merge_source(cat.db, MERGE) == f"{FOLDER}/R0002.DNG"
            assert sets.merge_source(cat.db, f"{FOLDER}/R0002.DNG") is None

    def test_the_folder_shows_the_merge_in_place_of_the_bracket(self):
        with tempfile.TemporaryDirectory() as d:
            cat, _ = _with_merge(Path(d))
            records = cat.db.get_photos_in_folder(FOLDER)
            shown = [r.filepath for r in sets.fold(records, sets.sets_in_folder(cat.db, FOLDER))]
            assert MERGE in shown
            assert not {f"{FOLDER}/R000{i}.DNG" for i in (1, 2, 3)} & set(shown)

    def test_a_star_reaches_the_frames_and_the_merge(self):
        with tempfile.TemporaryDirectory() as d:
            cat, _ = _with_merge(Path(d))
            assert set(sets.members_of(cat.db, MERGE)) == \
                {MERGE} | {f"{FOLDER}/R000{i}.DNG" for i in (1, 2, 3)}

    def test_scanning_again_leaves_the_merge_where_it_is(self):
        with tempfile.TemporaryDirectory() as d:
            cat, set_id = _with_merge(Path(d))
            result = sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(_READINGS))
            assert not result["changed"]
            assert sets.get_set(cat.db, set_id)["merged"] == MERGE

    def test_a_bracket_found_again_with_a_frame_less_keeps_its_merge(self):
        with tempfile.TemporaryDirectory() as d:
            cat, _ = _with_merge(Path(d))
            readings = dict(_READINGS)
            readings["R0003.DNG"] = {**readings["R0003.DNG"], "AutoBracketing": "Off"}
            with cat.db._connect() as conn:                 # changed since: read again
                conn.execute("UPDATE photos SET file_size = 2 WHERE filename = 'R0003.DNG'")
            sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(readings))
            info = sets.sets_in_folder(cat.db, FOLDER)
            assert info[MERGE]["merged"] and info[MERGE]["cover"]
            assert info[MERGE]["size"] == 2

    def test_merging_again_replaces_the_earlier_merge(self):
        with tempfile.TemporaryDirectory() as d:
            cat, set_id = _with_merge(Path(d))
            again = f"{FOLDER}/R0002-HDR-2.tif"
            cat.db.upsert_photo(PhotoRecord(filepath=again, filename="R0002-HDR-2.tif", folder=FOLDER,
                                            extension=".tif", file_size=1, camera="GR II"))
            sets.attach_merge(cat.db, set_id, again)
            assert sets.get_set(cat.db, set_id)["merged"] == again
            assert sets.merge_source(cat.db, MERGE) is None


class TestMergeSet:
    def test_a_style_bracket_is_not_merged(self):
        with tempfile.TemporaryDirectory() as d:
            cat = _catalog(Path(d), list(_READINGS))
            sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(_READINGS))
            style = sets.sets_in_folder(cat.db, FOLDER)[f"{FOLDER}/R0008.DNG"]["id"]
            with pytest.raises(ValueError):
                hdr_merge.merge_set(cat, style, [".dng", ".tif"])

    def test_a_bracket_is_merged_beside_its_middle_frame(self, monkeypatch):
        scene = _scene(120, 160)
        monkeypatch.setattr(hdr, "decode", lambda path, ev: _frame(scene, ev, ref_ev=-8.97))
        monkeypatch.setattr(hdr_merge, "copy_metadata", lambda src, dst: None)
        with tempfile.TemporaryDirectory() as d:
            cat = _catalog(Path(d), list(_READINGS))
            sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(_READINGS))
            cat.db.set_rating(f"{FOLDER}/R0002.DNG", 4)
            set_id = sets.sets_in_folder(cat.db, FOLDER)[f"{FOLDER}/R0001.DNG"]["id"]
            out = hdr_merge.merge_set(cat, set_id, [".dng", ".tif"])
            assert out["filepath"] == MERGE and out["frames"] == 3
            assert (Path(cat.library_root) / MERGE).exists()
            assert sets.get_set(cat.db, set_id)["merged"] == MERGE
            assert cat.db.get_photo(MERGE).rating == 4
