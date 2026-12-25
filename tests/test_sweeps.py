"""Finding panorama sweeps by themselves (catalog/sets.py find_sweeps,
overlap_of, and scan_folder with an overlap check)."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from catalog import sets
from catalog.sets import SweepFrame

from test_sets import FOLDER, _catalog, _reader, _ricoh

SETTINGS = "0.00625|8|24"


def _frames(times, camera="R6", settings=SETTINGS, prefix="F"):
    return [SweepFrame(f"{FOLDER}/{prefix}{i}.CR3", t, camera, settings) for i, t in enumerate(times)]


def _overlap(table=None, default="moved"):
    """An overlap check answering from ``table`` {(a, b): verdict} by file
    name, else ``default``; it remembers what it was asked."""
    table = table or {}
    asked = []

    def ask(first, second):
        a, b = Path(first).stem, Path(second).stem
        asked.append((a, b))
        verdict = table.get((a, b), default)
        return verdict, (0.3 if verdict == "moved" else 0.02 if verdict == "same" else None)
    ask.asked = asked
    return ask


def _names(found):
    return [[Path(m.filepath).stem for m in s.members] for s in found]


class TestFindSweeps:
    def test_frames_that_overlap_and_moved_are_a_sweep(self):
        found = sets.find_sweeps(_frames([0, 1.2, 2.5, 3.6, 5.0]), _overlap())
        assert _names(found) == [["F0", "F1", "F2", "F3", "F4"]]
        assert found[0].kind == "pano"

    def test_too_few_frames_are_no_sweep(self):
        assert sets.find_sweeps(_frames([0, 1.2]), _overlap()) == []

    def test_the_same_view_again_ends_the_run(self):
        found = sets.find_sweeps(_frames([0, 1, 2, 3, 4, 5, 6]), _overlap({("F3", "F4"): "same"}))
        assert _names(found) == [["F0", "F1", "F2", "F3"], ["F4", "F5", "F6"]]

    def test_frames_that_do_not_overlap_are_no_sweep(self):
        assert sets.find_sweeps(_frames([0, 1, 2, 3]), _overlap(default="apart")) == []

    def test_a_new_row_meets_the_start_of_the_row_before(self):
        # F3 starts the second row: it does not meet F2, the end of the first
        # row, but it does meet F0, its start.
        table = {("F2", "F3"): "apart", ("F1", "F3"): "apart", ("F0", "F3"): "moved"}
        found = sets.find_sweeps(_frames([0, 1, 2, 7, 8, 9]), _overlap(table))
        assert _names(found) == [["F0", "F1", "F2", "F3", "F4", "F5"]]

    def test_a_frame_that_hardly_moved_is_not_tried_as_a_new_row(self):
        check = _overlap({("F2", "F3"): "same"})
        sets.find_sweeps(_frames([0, 1, 2, 3]), check)
        assert ("F0", "F3") not in check.asked and ("F1", "F3") not in check.asked

    def test_a_long_pause_ends_the_run(self):
        found = sets.find_sweeps(_frames([0, 1, 2, 30, 31, 32]), _overlap())
        assert _names(found) == [["F0", "F1", "F2"], ["F3", "F4", "F5"]]

    def test_other_settings_end_the_run(self):
        frames = _frames([0, 1, 2]) + [SweepFrame(f"{FOLDER}/G0.CR3", 3, "R6", "0.01|8|24")]
        found = sets.find_sweeps(frames, _overlap())
        assert _names(found) == [["F0", "F1", "F2"]]

    def test_a_frame_with_unknown_settings_is_in_no_sweep(self):
        assert sets.find_sweeps(_frames([0, 1, 2], settings=""), _overlap()) == []

    def test_a_burst_is_not_a_sweep(self):
        # Ten frames a second following something that moved: they overlap and
        # move, but nobody turns a camera that fast.
        assert sets.find_sweeps(_frames([i * 0.1 for i in range(8)]), _overlap()) == []

    def test_a_second_camera_between_the_frames_does_not_end_the_sweep(self):
        r6 = _frames([0, 2, 4, 6])
        gr = _frames([1, 3, 5], camera="GR II", settings="0.002|5.6|18.3", prefix="R")
        frames = sorted(r6 + gr, key=lambda f: f.time)
        found = sets.find_sweeps(frames, _overlap())
        assert ["F0", "F1", "F2", "F3"] in _names(found)

    def test_pairs_that_cannot_be_in_a_sweep_are_not_matched(self):
        check = _overlap()
        sets.find_sweeps(_frames([0, 30, 60]), check)
        assert check.asked == []


# ── Matching two pictures ────────────────────────────────────────────

def _texture(h=600, w=1600, seed=4):
    import cv2

    rng = np.random.default_rng(seed)
    img = np.zeros((h, w), np.float32)
    for sigma in (1.5, 4, 10):
        img += cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma) * sigma
    img = (img - img.min()) / (img.max() - img.min()) * 255
    return img.astype(np.uint8)


class TestOverlapOf:
    def test_a_frame_moved_along(self):
        scene = _texture()
        verdict, shift = sets.overlap_of(scene[:, 0:400], scene[:, 140:540])
        assert verdict == "moved" and shift == pytest.approx(0.35, abs=0.03)

    def test_the_same_view_again(self):
        scene = _texture()
        verdict, shift = sets.overlap_of(scene[:, 0:400], scene[:, 8:408])
        assert verdict == "same" and shift < sets.SWEEP_MIN_SHIFT

    def test_two_views_that_do_not_meet(self):
        assert sets.overlap_of(_texture(seed=1)[:, :400], _texture(seed=2)[:, :400]) == ("apart", None)

    def test_one_upright_and_one_on_its_side_never_meet(self):
        scene = _texture()
        assert sets.overlap_of(scene[:, 0:400], scene[:300, 100:600])[0] == "apart"


# ── In a folder ──────────────────────────────────────────────────────

def _r6(when, t=1 / 160, n=8.0, f=24, iso=200):
    return {"ExposureTime": t, "FNumber": n, "ISO": iso, "FocalLength": f, "BracketMode": "Off",
            "DateTimeOriginal": f"2024:06:15 15:02:{int(when):02d}", "SubSecTimeOriginal": f"{int(when % 1 * 100):02d}"}


SWEEP = {f"LF{n}.CR3": _r6(10 + 1.5 * n) for n in range(5)}
SWEEP["LF5.CR3"] = _r6(50)                       # long after: not part of it


class TestScanFolder:
    def test_a_sweep_is_found_as_a_pano_set(self):
        with tempfile.TemporaryDirectory() as d:
            cat = _catalog(Path(d), list(SWEEP))
            out = sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(SWEEP), _overlap())
            assert out["sets"] == 1
            info = sets.sets_in_folder(cat.db, FOLDER)
            s = info[f"{FOLDER}/LF0.CR3"]
            assert s["kind"] == "pano" and s["source"] == "camera" and s["size"] == 5
            assert f"{FOLDER}/LF5.CR3" not in info

    def test_without_an_overlap_check_no_sweep_is_looked_for(self):
        with tempfile.TemporaryDirectory() as d:
            cat = _catalog(Path(d), list(SWEEP))
            assert sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(SWEEP))["sets"] == 0

    def test_each_pair_is_matched_once(self):
        with tempfile.TemporaryDirectory() as d:
            cat = _catalog(Path(d), list(SWEEP))
            sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(SWEEP), _overlap())
            again = _overlap()
            out = sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(SWEEP), again)
            assert again.asked == [] and not out["changed"]

    def test_a_pair_not_matched_this_time_is_asked_again(self):
        with tempfile.TemporaryDirectory() as d:
            cat = _catalog(Path(d), list(SWEEP))

            def no_thumbnails(first, second):
                return None, None
            sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(SWEEP), no_thumbnails)
            later = _overlap()
            out = sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(SWEEP), later)
            assert later.asked and out["sets"] == 1

    def test_a_bracket_is_not_taken_for_a_sweep(self):
        readings = {f"R{n}.DNG": _ricoh("AE", t=t, ec=ec, when="2024:06:15 14:40:21")
                    for n, (t, ec) in enumerate([(1 / 1250, -2), (1 / 320, 0), (1 / 80, 2)])}
        for e in readings.values():
            e["FocalLength"] = 18.3
        with tempfile.TemporaryDirectory() as d:
            cat = _catalog(Path(d), list(readings))
            sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(readings), _overlap())
            kinds = {s["kind"] for s in sets.sets_in_folder(cat.db, FOLDER).values()}
            assert kinds == {"exposure"}

    def test_a_sweep_let_go_is_not_found_again(self):
        with tempfile.TemporaryDirectory() as d:
            cat = _catalog(Path(d), list(SWEEP))
            sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(SWEEP), _overlap())
            set_id = sets.sets_in_folder(cat.db, FOLDER)[f"{FOLDER}/LF0.CR3"]["id"]
            sets.break_set(cat.db, set_id)
            sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(SWEEP), _overlap())
            assert sets.sets_in_folder(cat.db, FOLDER) == {}

    def test_a_file_read_before_settings_were_is_read_again(self):
        with tempfile.TemporaryDirectory() as d:
            cat = _catalog(Path(d), list(SWEEP))
            sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(SWEEP))
            with cat.db._connect() as conn:
                conn.execute("UPDATE bracket_marks SET settings = NULL")
            reader = _reader(SWEEP)
            sets.scan_folder(cat.db, cat.library_root, FOLDER, reader, _overlap())
            assert sorted(reader.calls[0]) == sorted(SWEEP)
