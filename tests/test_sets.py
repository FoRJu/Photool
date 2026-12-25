"""
Tests for sets (catalog/sets.py): reading a camera's bracket marks, grouping
frames into brackets, finding a folder's sets, and culling a set as one.

The maker-note readings are written out the way exiftool gives them, so a
reader can check them against a real file's dump.
"""

import tempfile
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from catalog import sets
from catalog.database import CatalogDB, PhotoRecord
from catalog.service import CatalogService


def _ricoh(bracket="Off", t=1 / 320, n=7.1, iso=100, ec=0, effect="Positive Film", contrast=6,
           when="2024:06:15 14:40:20"):
    return {"AutoBracketing": bracket, "ImageEffects": effect, "Contrast": contrast,
            "ExposureTime": t, "FNumber": n, "ISO": iso, "ExposureCompensation": ec,
            "DateTimeOriginal": when}


def _canon(shot=0, mode="Off", t=1 / 250, n=8.0, iso=200, when="2024:06:15 10:00:00", sub="10"):
    return {"BracketMode": mode, "AutoExposureBracketing": "On" if mode == "AEB" else "Off",
            "BracketShotNumber": shot, "ExposureTime": t, "FNumber": n, "ISO": iso,
            "DateTimeOriginal": when, "SubSecTimeOriginal": sub}


# ── Reading marks ────────────────────────────────────────────────────

class TestReadMark:
    def test_a_frame_shot_alone_has_no_mark(self):
        assert sets.read_mark(_ricoh()) is None
        assert sets.read_mark(_canon()) is None

    def test_a_ricoh_exposure_bracket(self):
        m = sets.read_mark(_ricoh("AE", t=1 / 80, ec=2))
        assert m.kind == "exposure"
        assert m.value == "+2"

    def test_frames_of_an_exposure_bracket_differ_by_their_exposure(self):
        dark = sets.read_mark(_ricoh("AE", t=1 / 1250, ec=-2))
        mid = sets.read_mark(_ricoh("AE", t=1 / 320, ec=0))
        assert dark.key != mid.key
        assert dark.ev < mid.ev

    def test_a_ricoh_effect_bracket_is_a_style_set(self):
        m = sets.read_mark(_ricoh("Effect", effect="Retro"))
        assert (m.kind, m.value) == ("style", "Retro")

    def test_a_ricoh_contrast_bracket_is_a_style_set(self):
        m = sets.read_mark(_ricoh("Contrast", contrast=9))
        assert (m.kind, m.value) == ("style", "contrast 9")

    def test_a_canon_exposure_bracket_carries_its_frame_number(self):
        m = sets.read_mark(_canon(shot=2, mode="AEB"))
        assert (m.kind, m.shot) == ("exposure", 2)

    def test_the_time_keeps_the_fraction_of_a_second(self):
        a = sets.shot_time(_canon(sub="10"))
        b = sets.shot_time(_canon(sub="85"))
        assert round(b - a, 2) == 0.75


# ── Grouping ─────────────────────────────────────────────────────────

def _frame(name, t, kind="exposure", key=None, shot=None, ev=None, camera="GR"):
    mark = None if kind is None else sets.Mark(kind, key or name, key or name, shot, ev)
    return sets.Frame(f"2024-06-15/{name}", t, mark, camera)


class TestGroup:
    def test_three_frames_of_one_bracket(self):
        found = sets.group([_frame("A1", 0, key="-2"), _frame("A2", 0.5, key="0"), _frame("A3", 1, key="+2")])
        assert [len(s.members) for s in found] == [3]

    def test_a_repeated_value_starts_the_next_bracket(self):
        # Two brackets fired two seconds apart: the second "-2" is a new set.
        keys = ["-2", "0", "+2", "-2", "0", "+2"]
        found = sets.group([_frame(f"A{i}", i * 0.5, key=k) for i, k in enumerate(keys)])
        assert [len(s.members) for s in found] == [3, 3]

    def test_a_long_pause_starts_again(self):
        found = sets.group([_frame("A1", 0, key="-2"), _frame("A2", 30, key="0")])
        assert found == []

    def test_a_frame_shot_alone_breaks_a_run(self):
        found = sets.group([_frame("A1", 0, key="-2"), _frame("B", 0.5, kind=None),
                            _frame("A2", 1, key="0")])
        assert found == []

    def test_kinds_do_not_mix(self):
        found = sets.group([_frame("A1", 0, key="-2"), _frame("S1", 0.5, kind="style", key="Retro")])
        assert found == []

    def test_a_camera_frame_number_going_back_starts_again(self):
        found = sets.group([_frame("C1", 0, key="a", shot=1), _frame("C2", 0.2, key="b", shot=2),
                            _frame("C3", 0.4, key="c", shot=1), _frame("C4", 0.6, key="d", shot=2)])
        assert [len(s.members) for s in found] == [2, 2]

    def test_two_cameras_never_share_a_set(self):
        found = sets.group([_frame("A1", 0, key="-2"), _frame("B1", 0.1, key="0", camera="R6")])
        assert found == []

    def test_an_exposure_bracket_shows_its_middle_exposure(self):
        found = sets.group([_frame("A1", 0, key="-2", ev=-9), _frame("A2", 0.5, key="0", ev=-7),
                            _frame("A3", 1, key="+2", ev=-5)])
        assert found[0].cover == "2024-06-15/A2"

    def test_a_style_bracket_shows_its_first_frame(self):
        found = sets.group([_frame("S1", 0, kind="style", key="B&W"), _frame("S2", 0, kind="style", key="Film")])
        assert found[0].cover == "2024-06-15/S1"


# ── A folder ─────────────────────────────────────────────────────────

FOLDER = "2024/2024-06-15"


def _catalog(tmp: Path, names: list[str]) -> CatalogService:
    lib = tmp / "lib"
    (lib / FOLDER).mkdir(parents=True)
    db = CatalogDB(str(tmp / "catalog.db"))
    for name in names:
        (lib / FOLDER / name).write_bytes(b"x")
        db.upsert_photo(PhotoRecord(
            filepath=f"{FOLDER}/{name}", filename=name, folder=FOLDER,
            extension=Path(name).suffix.lower(), file_size=1, camera="GR II",
            capture_date="2024:06:15 14:40:00"))
    return CatalogService(db, str(lib))


def _reader(readings: dict):
    calls = []

    def read(paths, tags):
        calls.append([p.name for p in paths])
        return {str(p): readings[p.name] for p in paths if p.name in readings}
    read.calls = calls
    return read


# Two exposure brackets, a frame alone, and a style bracket.
_READINGS = {
    "R0001.DNG": _ricoh("AE", t=1 / 1250, ec=-2, when="2024:06:15 14:40:20"),
    "R0002.DNG": _ricoh("AE", t=1 / 320, ec=0, when="2024:06:15 14:40:21"),
    "R0003.DNG": _ricoh("AE", t=1 / 80, ec=2, when="2024:06:15 14:40:21"),
    "R0004.DNG": _ricoh("AE", t=1 / 1250, ec=-2, when="2024:06:15 14:40:33"),
    "R0005.DNG": _ricoh("AE", t=1 / 320, ec=0, when="2024:06:15 14:40:33"),
    "R0006.DNG": _ricoh("AE", t=1 / 80, ec=2, when="2024:06:15 14:40:33"),
    "R0007.DNG": _ricoh(when="2024:06:15 14:41:00"),
    "R0008.DNG": _ricoh("Effect", effect="High-contrast B&W", when="2024:06:15 14:42:00"),
    "R0009.DNG": _ricoh("Effect", effect="Positive Film", when="2024:06:15 14:42:00"),
    "R0010.DNG": _ricoh("Effect", effect="Retro", when="2024:06:15 14:42:00"),
}


class TestScanFolder:
    def _scanned(self, tmp):
        cat = _catalog(tmp, list(_READINGS))
        reader = _reader(_READINGS)
        result = sets.scan_folder(cat.db, cat.library_root, FOLDER, reader)
        return cat, reader, result

    def test_finds_the_brackets(self):
        with tempfile.TemporaryDirectory() as d:
            cat, _, result = self._scanned(Path(d))
            assert result["sets"] == 3
            found = sets.sets_in_folder(cat.db, FOLDER)
            kinds = sorted({(s["id"], s["kind"], s["size"]) for s in found.values()}, key=lambda x: x[0])
            assert [(k, n) for _, k, n in kinds] == [("exposure", 3), ("exposure", 3), ("style", 3)]
            assert f"{FOLDER}/R0007.DNG" not in found

    def test_each_file_is_read_once(self):
        with tempfile.TemporaryDirectory() as d:
            cat, reader, _ = self._scanned(Path(d))
            again = sets.scan_folder(cat.db, cat.library_root, FOLDER, reader)
            assert again["read"] == 0
            assert again["changed"] is False
            assert len(reader.calls) == 1

    def test_the_grid_folds_a_set_to_its_cover(self):
        with tempfile.TemporaryDirectory() as d:
            cat, _, _ = self._scanned(Path(d))
            records = cat.db.get_photos_in_folder(FOLDER, sort_by="filename")
            folded = sets.fold(records, sets.sets_in_folder(cat.db, FOLDER))
            assert [r.filename for r in folded] == ["R0002.DNG", "R0005.DNG", "R0007.DNG", "R0008.DNG"]

    def test_a_star_on_one_frame_goes_to_the_whole_set(self):
        with tempfile.TemporaryDirectory() as d:
            cat, _, _ = self._scanned(Path(d))
            cat.set_rating(f"{FOLDER}/R0009.DNG", 2)
            stars = {r.filename: r.rating for r in cat.db.get_photos_in_folder(FOLDER)}
            assert stars["R0008.DNG"] == stars["R0009.DNG"] == stars["R0010.DNG"] == 2
            assert stars["R0007.DNG"] == 0
            assert stars["R0002.DNG"] == 0

    def test_a_reject_goes_to_the_whole_set(self):
        with tempfile.TemporaryDirectory() as d:
            cat, _, _ = self._scanned(Path(d))
            cat.set_flag(f"{FOLDER}/R0002.DNG", -1)
            flags = {r.filename: r.flag for r in cat.db.get_photos_in_folder(FOLDER)}
            assert [flags[f"R000{i}.DNG"] for i in (1, 2, 3, 4)] == [-1, -1, -1, 0]

    def test_a_set_broken_up_stays_broken(self):
        with tempfile.TemporaryDirectory() as d:
            cat, reader, _ = self._scanned(Path(d))
            style = sets.sets_in_folder(cat.db, FOLDER)[f"{FOLDER}/R0008.DNG"]["id"]
            assert sets.break_set(cat.db, style)
            sets.scan_folder(cat.db, cat.library_root, FOLDER, reader)
            assert f"{FOLDER}/R0008.DNG" not in sets.sets_in_folder(cat.db, FOLDER)
            assert len({s["id"] for s in sets.sets_in_folder(cat.db, FOLDER).values()}) == 2

    def test_a_chosen_cover_survives_a_scan(self):
        with tempfile.TemporaryDirectory() as d:
            cat, reader, _ = self._scanned(Path(d))
            first = sets.sets_in_folder(cat.db, FOLDER)[f"{FOLDER}/R0001.DNG"]["id"]
            assert sets.set_cover(cat.db, first, f"{FOLDER}/R0003.DNG")
            sets.scan_folder(cat.db, cat.library_root, FOLDER, reader)
            assert sets.get_set(cat.db, first)["cover"] == f"{FOLDER}/R0003.DNG"


class TestByHand:
    def test_a_sweep_put_together_by_hand(self):
        with tempfile.TemporaryDirectory() as d:
            names = [f"IMG_{i:04d}.CR3" for i in range(1, 6)]
            cat = _catalog(Path(d), names)
            made = sets.make_set(cat.db, [f"{FOLDER}/{n}" for n in names[:4]], "pano")
            assert made["kind"] == "pano" and made["source"] == "hand"
            assert made["cover"] == f"{FOLDER}/IMG_0001.CR3"
            assert len(made["members"]) == 4

    def test_one_photo_is_not_a_set(self):
        with tempfile.TemporaryDirectory() as d:
            cat = _catalog(Path(d), ["IMG_0001.CR3"])
            assert sets.make_set(cat.db, [f"{FOLDER}/IMG_0001.CR3", f"{FOLDER}/missing.CR3"]) is None

    def test_a_set_by_hand_holds_its_frames_against_the_camera(self):
        with tempfile.TemporaryDirectory() as d:
            cat = _catalog(Path(d), list(_READINGS))
            sets.make_set(cat.db, [f"{FOLDER}/R0003.DNG", f"{FOLDER}/R0007.DNG"], "other")
            sets.scan_folder(cat.db, cat.library_root, FOLDER, _reader(_READINGS))
            found = sets.sets_in_folder(cat.db, FOLDER)
            assert found[f"{FOLDER}/R0003.DNG"]["source"] == "hand"
            assert found[f"{FOLDER}/R0001.DNG"]["size"] == 2   # the camera's bracket, less the frame taken

    def test_a_raw_and_its_jpeg_answer_as_one(self):
        with tempfile.TemporaryDirectory() as d:
            names = ["IMG_0001.CR3", "IMG_0001.JPG", "IMG_0002.CR3", "IMG_0002.JPG"]
            cat = _catalog(Path(d), names)
            made = sets.make_set(cat.db, [f"{FOLDER}/IMG_0001.JPG", f"{FOLDER}/IMG_0002.JPG"], "pano")
            assert made["cover"] == f"{FOLDER}/IMG_0001.CR3"
            assert set(sets.sets_in_folder(cat.db, FOLDER)) == {f"{FOLDER}/{n}" for n in names}
            cat.set_rating(f"{FOLDER}/IMG_0001.JPG", 3)
            assert all(r.rating == 3 for r in cat.db.get_photos_in_folder(FOLDER))

    def test_the_kind_must_be_known(self):
        with tempfile.TemporaryDirectory() as d:
            cat = _catalog(Path(d), ["a.CR3", "b.CR3"])
            try:
                sets.make_set(cat.db, [f"{FOLDER}/a.CR3", f"{FOLDER}/b.CR3"], "collage")
            except ValueError:
                return
            raise AssertionError("an unknown kind was accepted")
