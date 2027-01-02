"""Clearing out rejected photos (catalog/cleanup.py, api/cleanup.py): what goes,
what is kept back, that it all comes back, and who may ask."""

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from catalog import cleanup, sets

from test_export_safety import HOME, LAN, _pair, env  # noqa: F401 (env is a fixture)
from test_missing import _everything
from test_sets import FOLDER, _catalog

NAMES = ["A.CR3", "A.JPG", "B.JPG", "C.CR3", "C.JPG", "C.PSD", "D.JPG", "E.CR3", "E.JPG"]


def p(name):
    return f"{FOLDER}/{name}"


@pytest.fixture
def cat(tmp_path):
    cat = _catalog(tmp_path, NAMES)
    for i, n in enumerate(NAMES):
        (Path(cat.library_root) / p(n)).write_bytes(n.encode() * (i + 1))
    cat.index_folder(FOLDER, [".jpg", ".cr3", ".psd"])       # the sizes they really are
    return cat


def _files(cat):
    """Every file of the library but the removed ones, with its bytes."""
    root = Path(cat.library_root)
    return {f.relative_to(root).as_posix(): f.read_bytes() for f in root.rglob("*")
            if f.is_file() and cleanup.REMOVED_DIR not in f.parts}


def _listed(cat):
    return {u["filepath"]: u for u in cleanup.rejected(cat.db, cat.library_root)}


def _remove(cat, *names, anyway=()):
    return cleanup.remove(cat.db, cat.library_root, [p(n) for n in names], [p(n) for n in anyway])


def _empty(cat):
    now = cleanup.removed(cat.library_root)
    return cleanup.empty(cat.db, cat.library_root, len(now), sum(u["bytes"] for u in now))


def test_a_raw_goes_with_its_rejected_jpeg_and_all_comes_back(cat):
    cat.db.set_flag(p("A.JPG"), -1)                          # the grid marks the one it shows
    (Path(cat.library_root) / p("A.CR3.xmp")).write_text("marks")
    (Path(cat.library_root) / p("A.xmp")).write_text("lightroom's")
    files, rows = _files(cat), _everything(cat.db)
    assert _listed(cat)[p("A.JPG")]["files"] == [p("A.CR3"), p("A.JPG")]
    out = _remove(cat, "A.JPG")
    assert out["removed"] == 1 and out["kept"] == []
    assert not [f for f in _files(cat) if "/A." in f]
    assert cat.db.get_photo(p("A.CR3")) is None and cat.db.get_photo(p("B.JPG")) is not None
    cat.index_folder(FOLDER, [".jpg", ".cr3", ".psd"])       # opening the folder changes nothing
    (waiting,) = cleanup.removed(cat.library_root)
    assert (Path(cat.library_root) / waiting["at"]).is_file()

    assert cleanup.restore(cat.db, cat.library_root, [waiting["id"]]) == {"restored": 1, "kept": []}
    assert _files(cat) == files and _everything(cat.db) == rows
    assert cleanup.removed(cat.library_root) == []


def test_only_rejected_photos_go(cat):
    out = _remove(cat, "B.JPG", anyway=["B.JPG"])
    assert out["removed"] == 0 and out["kept"][0]["why"] == "no longer rejected"
    assert p("B.JPG") in _files(cat)


@pytest.mark.parametrize("wanted, why", [
    (lambda cat: cat.db.set_rating(p("A.CR3"), 3), "stars"),
    (lambda cat: cat.db.set_flag(p("A.CR3"), 1), "picked"),
    (lambda cat: cat.db.set_photo_edit(p("A.CR3"), {"exposure": 0.5}), "edited"),
    (lambda cat: sets.make_set(cat.db, [p("A.CR3"), p("B.JPG")], "pano"), "set"),
    (lambda cat: cat.db.add_to_basket(p("A.CR3"), FOLDER, "A.CR3", owner="device:2"), "basket"),
])
def test_what_says_it_is_wanted_keeps_it_unless_ticked(cat, wanted, why):
    cat.db.set_flag(p("A.JPG"), -1)
    assert _listed(cat)[p("A.JPG")]["reasons"] == []
    wanted(cat)                                              # on the RAW, after the list was drawn
    assert why in " ".join(_listed(cat)[p("A.JPG")]["reasons"])
    out = _remove(cat, "A.JPG")
    assert out["removed"] == 0 and why in out["kept"][0]["why"]
    assert _remove(cat, "A.JPG", anyway=["A.JPG"])["removed"] == 1


def test_an_edited_copy_of_the_same_name_is_never_taken_along(cat):
    cat.db.set_flag(p("C.JPG"), -1)
    assert "C.PSD" in _listed(cat)[p("C.JPG")]["reasons"][0]
    assert _remove(cat, "C.JPG", anyway=["C.JPG"])["removed"] == 1
    assert p("C.PSD") in _files(cat) and p("C.CR3") not in _files(cat)


def test_a_photo_is_never_split_when_a_file_cannot_move(cat, monkeypatch):
    for n in ("D.JPG", "E.JPG"):
        cat.db.set_flag(p(n), -1)
    files, real = _files(cat), os.rename

    def rename(a, b):
        if Path(a).name == "E.JPG":
            raise PermissionError("in use")
        real(a, b)
    monkeypatch.setattr(cleanup.os, "rename", rename)
    out = _remove(cat, "E.JPG", "D.JPG")
    assert out["removed"] == 1 and "in use" in out["kept"][0]["why"]
    now = _files(cat)
    assert now[p("E.CR3")] == files[p("E.CR3")] and p("E.JPG") in now
    assert cat.db.get_photo(p("E.CR3")) is not None
    assert [u["filename"] for u in cleanup.removed(cat.library_root)] == ["D.JPG"]


def test_restoring_never_writes_over_a_file(cat):
    cat.db.set_flag(p("D.JPG"), -1)
    _remove(cat, "D.JPG")
    (Path(cat.library_root) / p("D.JPG")).write_bytes(b"a new one")
    (waiting,) = cleanup.removed(cat.library_root)
    out = cleanup.restore(cat.db, cat.library_root, [waiting["id"]])
    assert out["restored"] == 0 and len(out["kept"]) == 1
    assert _files(cat)[p("D.JPG")] == b"a new one" and len(cleanup.removed(cat.library_root)) == 1


def test_emptying_erases_the_removed_and_nothing_else(cat):
    for n in ("A.JPG", "D.JPG"):
        cat.db.set_flag(p(n), -1)
    _remove(cat, "A.JPG", "D.JPG")
    stray = next((Path(cat.library_root) / cleanup.REMOVED_DIR).iterdir()) / "mine.txt"
    stray.write_text("put here by hand")
    left = _files(cat)
    with pytest.raises(ValueError):                          # not what was agreed to
        cleanup.empty(cat.db, cat.library_root, 1, 5)
    assert len(cleanup.removed(cat.library_root)) == 2
    assert _empty(cat)["erased"] == 2
    assert _files(cat) == left and stray.exists() and cleanup.removed(cat.library_root) == []
    with cat.db._connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM missing_photos").fetchone()[0] == 0


def test_a_manifest_that_points_outside_erases_nothing(cat):
    import json

    cat.db.set_flag(p("D.JPG"), -1)
    _remove(cat, "D.JPG")
    manifest = next((Path(cat.library_root) / cleanup.REMOVED_DIR).glob("*/manifest.json"))
    record = json.loads(manifest.read_text())
    record["units"][0]["files"][0]["path"] = f"../../{p('B.JPG')}"
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        cleanup.empty(cat.db, cat.library_root, 1, 1)
    assert p("B.JPG") in _files(cat)


# ── Who may ask ──────────────────────────────────────────────────────

ASKS = [("get", "/api/cleanup", None), ("post", "/api/cleanup/remove", {"filepaths": ["x"]}),
        ("post", "/api/cleanup/restore", {"ids": ["x"]}), ("post", "/api/cleanup/empty", {"count": 1, "bytes": 1})]


@pytest.mark.parametrize("method, path, body", ASKS)
def test_only_photools_own_page_on_this_computer(env, method, path, body):  # noqa: F811
    app, _, _ = env

    def ask(client, **headers):
        return client.request(method, path, json=body, headers=headers).status_code
    here = TestClient(app, client=HOME, base_url="http://localhost:8000")
    assert ask(here) in (200, 409)
    assert ask(here, Origin="http://localhost:8000") in (200, 409)
    assert ask(_pair(app)) == 403                            # a paired device
    assert ask(TestClient(app, client=LAN, base_url="http://localhost:8000")) == 401
    assert ask(here, Origin="https://example.com") == 403    # another site, in this browser
    assert ask(here, **{"Sec-Fetch-Site": "cross-site"}) == 403
    assert ask(TestClient(app, client=HOME, base_url="http://example.com")) == 403
    assert ask(here, **{"X-Forwarded-For": "192.168.1.20"}) in (401, 403)


def test_agents_have_no_command_for_it():
    from commands import registry
    import commands  # noqa: F401

    named = [n for n in dir(registry) if isinstance(getattr(registry, n), dict)]
    for n in named:
        assert not [k for k in getattr(registry, n) if "clean" in str(k) or "remove" in str(k).lower()
                    and "photo" in str(k).lower()]
