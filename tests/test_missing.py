"""Photos whose file has gone: put away whole, and put back as they were
(catalog/missing.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from catalog import missing, pano_stitch, sets

from test_sets import FOLDER, _catalog

NAMES = ["A.JPG", "B.JPG", "C.JPG", "D.JPG"]
A, B, C, D = (f"{FOLDER}/{n}" for n in NAMES)


@pytest.fixture
def cat(tmp_path):
    return _catalog(tmp_path, NAMES)


def _index(cat):
    return cat.index_folder(FOLDER, [".jpg"])


def _file(cat, fp):
    return Path(cat.library_root) / fp


def _everything(db):
    """All rows of every table, but for row numbers and the counters."""
    with db._connect() as conn:
        out = {}
        for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
            if t in ("library_changes", "sqlite_sequence"):
                continue
            cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{t}")') if r[1] != "id"]
            out[t] = sorted(repr(tuple(r)) for r in conn.execute(f'SELECT {", ".join(cols)} FROM "{t}"'))
        return out


def _told(cat):
    """Say all sorts of things about photo A."""
    db = cat.db
    cat.set_rating(A, 4)
    cat.set_color_label(A, 2)
    db.set_photo_tags(A, ["Band Review"])
    cat.set_photo_edit(A, {"exposure": 0.5})
    db.add_drawn_face(A, 0.1, 0.1, 0.2, 0.2)
    with db._connect() as conn:
        conn.execute("INSERT INTO person_clusters (id, name) VALUES (7, 'Robin')")
        conn.execute("UPDATE photo_faces SET cluster_id = 7, embedding = ? WHERE filepath = ?",
                     (np.arange(4, dtype=np.float32).tobytes(), A))


def test_it_leaves_the_library_and_comes_back_as_it_was(cat):
    _told(cat)
    before = _everything(cat.db)
    held = _file(cat, A).read_bytes()
    _file(cat, A).unlink()
    assert _index(cat)["hidden"] == 1
    assert cat.db.get_photo(A) is None
    assert [p.filepath for p in cat.db.get_photos_in_folder(FOLDER)] == [B, C, D]
    now = _everything(cat.db)
    assert not any(A in row for t, rows in now.items() if t != "missing_photos" for row in rows)
    assert _index(cat)["hidden"] == 0                        # said once

    _file(cat, A).write_bytes(held)
    _index(cat)
    assert _everything(cat.db) == before


def test_a_folder_or_drive_that_is_away_hides_nothing(cat):
    folder = Path(cat.library_root) / FOLDER
    folder.rename(folder.with_name("elsewhere"))
    _index(cat)
    folder.mkdir()                                           # there, but empty
    _index(cat)
    assert cat.db.get_photo(A) is not None and missing.in_folder(cat.db, FOLDER) == []


def test_a_kind_of_file_no_longer_listed_is_not_missing(cat):
    (Path(cat.library_root) / FOLDER / "E.CR3").write_bytes(b"x")
    assert cat.index_folder(FOLDER, [".cr3"])["hidden"] == 0
    assert cat.db.get_photo(A) is not None


def test_a_face_does_not_come_back_as_someone_else(cat):
    _told(cat)
    missing.put_away(cat.db, [A])
    with cat.db._connect() as conn:
        conn.execute("UPDATE person_clusters SET name = 'Sam' WHERE id = 7")
    missing.bring_back(cat.db, [A])
    with cat.db._connect() as conn:
        assert [r[0] for r in conn.execute("SELECT cluster_id FROM photo_faces WHERE filepath = ?", (A,))] == [0]


def test_its_place_in_a_set_is_kept(cat):
    made = sets.make_set(cat.db, [A, B, C], "pano")["id"]
    missing.put_away(cat.db, [A])
    assert [f["filepath"] for f in sets.bracket_frames(cat.db, made)] == [B, C]
    assert sets.get_set(cat.db, made)["cover"] == B          # never a cover that is not there
    missing.bring_back(cat.db, [A])
    assert [f["filepath"] for f in sets.bracket_frames(cat.db, made)] == [A, B, C]
    assert sets.get_set(cat.db, made)["cover"] == A


def test_a_sweep_is_stitched_without_a_frame_that_has_gone(tmp_path, monkeypatch):
    from adjust import pano

    names = [f"F{i}.CR3" for i in range(4)]
    cat = _catalog(tmp_path, names)
    made = sets.make_set(cat.db, [f"{FOLDER}/{n}" for n in names], "pano")["id"]
    _file(cat, f"{FOLDER}/F1.CR3").unlink()
    seen = []

    def stitch(paths, evs, **kw):
        seen.extend(p.name for p in paths)
        return {"rgb": np.zeros((4, 8, 3), np.float32), "used": [0, 1, 2], "dropped": [],
                "geometry": {"projection": "spherical", "scale": 100.0, "origin": [0, 0],
                             "size": [8, 4], "crop": [0, 0, 8, 4]}}
    monkeypatch.setattr(pano, "stitch", stitch)
    from catalog import hdr_merge

    monkeypatch.setattr(hdr_merge, "copy_metadata", lambda *a: None)
    out = pano_stitch.stitch_set(cat, made, [".cr3", ".tif"])
    assert seen == ["F0.CR3", "F2.CR3", "F3.CR3"]
    assert out["missing"] == [f"{FOLDER}/F1.CR3"]
