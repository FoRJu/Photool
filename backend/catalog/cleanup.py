"""
Clearing out rejected photos, in two steps.

**Remove** moves a photo's files into ``<library>/.removed/<batch>/<their own
folders>``, on the same drive, and puts what the catalog knows of them away
(catalog/missing.py). Nothing is erased, no space is freed, and **restore** puts
files and stars back as they were. **Empty** erases what is in ``.removed``, and
is the only thing in Photool that erases a photograph.

A RAW and its JPEG are one photo here, as in the grid: a reject marks the one
the grid shows, and both go, unless either of them says it is wanted. What says
so (:func:`_reasons`) is looked at again when the photo is removed, not only
when the list was drawn.

Each batch has a ``manifest.json``, written before its first file moves, so a
run cut short can still be restored, and restored without the catalog. Only
files a manifest names are ever erased.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Iterable

from catalog import missing

logger = logging.getLogger(__name__)

# A dot folder: never walked for photographs (api.routes, catalog.service).
REMOVED_DIR = ".removed"
MANIFEST = "manifest.json"
_JPEG = {".jpg", ".jpeg"}
_lock = threading.Lock()


def _raw_extensions():
    from export.engine import _RAW_EXTENSIONS

    return _RAW_EXTENSIONS


# ── What could go ────────────────────────────────────────────────────

def _photos_with(conn, folder: str, base: str) -> list:
    return conn.execute("SELECT filepath, filename, folder, extension, base_name, rating, flag FROM photos "
                        "WHERE folder = ? AND base_name = ?", (folder, base)).fetchall()


def _unit(conn, row) -> list:
    """The files that are one photo with ``row``: a RAW and its JPEG. Anything
    else of that name (a PSD, a TIFF) is a picture of its own."""
    pairs = _JPEG | _raw_extensions()
    if row["extension"].lower() not in pairs:
        return [row]
    return [r for r in _photos_with(conn, row["folder"], row["base_name"]) if r["extension"].lower() in pairs]


def _reasons(conn, unit: list) -> list[str]:
    """Why this rejected photo may be wanted after all; empty when nothing says so."""
    paths = [r["filepath"] for r in unit]
    marks = ",".join("?" * len(paths))

    def any_row(sql):
        return conn.execute(sql.format(marks=marks), paths).fetchone() is not None

    out = []
    if any(r["rating"] > 0 for r in unit):
        out.append("has stars")
    if any(r["flag"] > 0 for r in unit):
        out.append("its other file is picked")
    if (any_row("SELECT 1 FROM photo_edits WHERE filepath IN ({marks}) AND settings NOT IN ('', '{{}}')")
            or any_row("SELECT 1 FROM photo_versions WHERE filepath IN ({marks})")):
        out.append("edited")
    if any_row("SELECT 1 FROM photo_set_members WHERE filepath IN ({marks})"):
        out.append("in a set")
    if any_row("SELECT 1 FROM export_basket WHERE filepath IN ({marks})"):
        out.append("in an export basket")
    raws = [r for r in unit if r["extension"].lower() in _raw_extensions()]
    others = [r["filename"] for r in _photos_with(conn, unit[0]["folder"], unit[0]["base_name"])
              if r["filepath"] not in paths]
    if len(raws) > 1:
        others += [r["filename"] for r in raws if r["flag"] >= 0]
    if others:
        out.append("another file has its name: " + ", ".join(sorted(others)))
    return out


def _sidecars(root: Path, unit: list) -> list[str]:
    """The small files that belong to a photo's files: their marks and edits.
    ``NAME.xmp`` is Lightroom's for a RAW, and NAME may have other files."""
    out = []
    for r in unit:
        out += [r["filepath"] + ".xmp", r["filepath"] + ".copies.json"]
    if any(r["extension"].lower() in _raw_extensions() for r in unit):
        out.append(f'{unit[0]["folder"]}/{unit[0]["base_name"]}.xmp')
    return [p for p in out if (root / p).is_file()]


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def rejected(db, library_root) -> list[dict]:
    """Every rejected photo in the library: its files, their size on the disk,
    and the reasons to think twice about it."""
    root = Path(library_root)
    out, seen = [], set()
    with db._connect() as conn:
        rows = conn.execute("SELECT filepath, filename, folder, extension, base_name, rating, flag FROM photos "
                            "WHERE flag < 0 ORDER BY folder, filename").fetchall()
        for row in rows:
            if row["filepath"] in seen:
                continue
            unit = _unit(conn, row)
            seen.update(r["filepath"] for r in unit)
            files = [r["filepath"] for r in unit]
            if not any((root / f).is_file() for f in files):
                continue
            out.append({"filepath": row["filepath"], "filename": row["filename"], "folder": row["folder"],
                        "files": files, "bytes": sum(_size(root / f) for f in files),
                        "reasons": _reasons(conn, unit)})
    return out


# ── Removing ─────────────────────────────────────────────────────────

def remove(db, library_root, filepaths: Iterable[str], anyway: Iterable[str] = ()) -> dict:
    """Move these rejected photos out of the library. ``anyway``: the ones the
    person ticked knowing there was a reason not to. A photo that is no longer
    rejected, or that has gained a reason, stays, and is named in ``kept``."""
    root = Path(library_root)
    anyway = set(anyway)
    kept: list[dict] = []
    units: list[dict] = []
    with _lock:
        seen: set[str] = set()
        with db._connect() as conn:
            for fp in dict.fromkeys(filepaths):
                row = conn.execute("SELECT filepath, filename, folder, extension, base_name, rating, flag "
                                   "FROM photos WHERE filepath = ?", (fp,)).fetchone()
                if row is None or fp in seen:
                    continue
                unit = _unit(conn, row)
                seen.update(r["filepath"] for r in unit)
                if not any(r["flag"] < 0 for r in unit):
                    kept.append({"filepath": fp, "why": "no longer rejected"})
                    continue
                reasons = _reasons(conn, unit)
                if reasons and fp not in anyway:
                    kept.append({"filepath": fp, "why": "; ".join(reasons)})
                    continue
                photos = [r["filepath"] for r in unit if (root / r["filepath"]).is_file()]
                if not photos:
                    kept.append({"filepath": fp, "why": "its file is not on the disk"})
                    continue
                files = photos + _sidecars(root, unit)
                units.append({"id": uuid.uuid4().hex[:12], "filepath": photos[0] if fp not in photos else fp,
                              "photos": photos,
                              "files": [{"path": p, "bytes": _size(root / p)} for p in files]})
        if not units:
            return {"removed": 0, "bytes": 0, "kept": kept}

        name = f"{datetime.now():%Y-%m-%d %H%M%S} {uuid.uuid4().hex[:4]}"
        batch = root / REMOVED_DIR / name
        batch.mkdir(parents=True)
        _write(batch, {"removed_at": time.time(), "units": units})

        gone, size = [], 0
        for unit in units:
            try:
                _move_all(root, batch, [f["path"] for f in unit["files"]])
            except OSError as e:
                logger.warning("Could not remove %s: %s", unit["filepath"], e)
                kept.append({"filepath": unit["filepath"], "why": "its file is in use, or could not be moved"})
                unit["files"] = []
                continue
            gone.append(unit)
            size += sum(f["bytes"] for f in unit["files"])
            missing.put_away(db, unit["photos"])
        left = [u for u in units if u["files"]]
        if left:
            _write(batch, {"removed_at": time.time(), "units": left})
        else:
            _tidy(batch)
        logger.info("Removed %d rejected photo(s) to %s", len(gone), batch)
        return {"removed": len(gone), "bytes": size, "kept": kept}


def _move_all(source: Path, target: Path, paths: list[str]) -> None:
    """Move every one of ``paths``, or none: a photo is never split in two. Never
    over a file that is there."""
    done: list[str] = []
    try:
        for p in paths:
            to = target / p
            if to.exists():
                raise FileExistsError(f"{to} is already there")
            to.parent.mkdir(parents=True, exist_ok=True)
            os.rename(source / p, to)            # the same drive: at once, or not at all
            done.append(p)
    except OSError:
        for p in reversed(done):
            os.rename(target / p, source / p)
        raise


# ── What has been removed ────────────────────────────────────────────

def _write(batch: Path, record: dict) -> None:
    part = batch / (MANIFEST + ".part")
    part.write_text(json.dumps(record, indent=1), encoding="utf-8")
    os.replace(part, batch / MANIFEST)


def _batches(root: Path) -> list[tuple[Path, dict]]:
    top = root / REMOVED_DIR
    out = []
    for batch in sorted(top.iterdir(), reverse=True) if top.is_dir() else []:
        try:
            record = json.loads((batch / MANIFEST).read_text(encoding="utf-8"))
            if isinstance(record.get("units"), list):
                out.append((batch, record))
        except (OSError, ValueError, AttributeError):
            continue                             # not one of ours: left alone
    return out


def _inside(batch: Path, path: str) -> Path:
    """``path`` of a manifest, as a place in its batch and nowhere else."""
    full = (batch / path).resolve()
    if batch.resolve() not in full.parents:
        raise ValueError(f"Not inside the removed folder: {path}")
    return full


def removed(library_root) -> list[dict]:
    """Every photo waiting in the removed folder, newest first."""
    root = Path(library_root)
    out = []
    for batch, record in _batches(root):
        for unit in record["units"]:
            here = [f for f in unit["files"] if _inside(batch, f["path"]).is_file()]
            if not here:
                continue
            out.append({"id": unit["id"], "filepath": unit["filepath"],
                        "filename": unit["filepath"].rsplit("/", 1)[-1],
                        "folder": unit["filepath"].rpartition("/")[0],
                        "at": f'{REMOVED_DIR}/{batch.name}/{unit["filepath"]}',
                        "photos": len(unit["photos"]), "removed_at": record.get("removed_at", 0),
                        "bytes": sum(_size(batch / f["path"]) for f in here)})
    return out


def restore(db, library_root, ids: Iterable[str]) -> dict:
    """Put removed photos back where they were, with their marks. One whose place
    has been taken by another file of its name stays removed, named in ``kept``."""
    root = Path(library_root)
    wanted = set(ids)
    back, kept = 0, []
    with _lock:
        for batch, record in _batches(root):
            left = []
            for unit in record["units"]:
                if unit["id"] not in wanted:
                    left.append(unit)
                    continue
                here = [f["path"] for f in unit["files"] if _inside(batch, f["path"]).is_file()]
                try:
                    _move_all(batch, root, here)
                except FileExistsError:
                    kept.append({"filepath": unit["filepath"], "why": "a file of that name is in its folder now"})
                    left.append(unit)
                    continue
                except OSError as e:
                    logger.warning("Could not restore %s: %s", unit["filepath"], e)
                    kept.append({"filepath": unit["filepath"], "why": "its file could not be moved"})
                    left.append(unit)
                    continue
                missing.bring_back(db, unit["photos"])
                back += 1
            if len(left) != len(record["units"]):
                _settle(batch, record, left)
    return {"restored": back, "kept": kept}


def empty(db, library_root, count: int, size: int) -> dict:
    """Erase every removed photo, for good. ``count`` and ``size`` are what the
    person was shown and agreed to: anything else there now, and nothing is
    erased."""
    root = Path(library_root)
    with _lock:
        now = removed(root)
        if len(now) != count or sum(u["bytes"] for u in now) != size:
            raise ValueError("What is in Removed has changed; look again before emptying it")
        erased, freed, failed = 0, 0, 0
        for batch, record in _batches(root):
            left = []
            for unit in record["units"]:
                ok = True
                for f in unit["files"]:
                    path = _inside(batch, f["path"])
                    held = _size(path)
                    try:
                        path.unlink(missing_ok=True)
                        freed += held
                    except OSError as e:
                        logger.warning("Could not erase %s: %s", path, e)
                        ok = False
                if not ok:
                    left.append(unit)
                    failed += 1
                    continue
                erased += 1
                with db._connect() as conn:
                    conn.executemany("DELETE FROM missing_photos WHERE filepath = ?",
                                     [(p,) for p in unit["photos"] if not (root / p).exists()])
            _settle(batch, record, left)
        logger.info("Emptied Removed: %d photo(s), %d bytes", erased, freed)
        return {"erased": erased, "bytes": freed, "failed": failed}


def _settle(batch: Path, record: dict, left: list) -> None:
    if left:
        _write(batch, {**record, "units": left})
    else:
        _tidy(batch)


def _tidy(batch: Path) -> None:
    """Take away a finished batch: its manifest and its empty folders. A file no
    manifest named is not ours, and keeps its folder."""
    (batch / MANIFEST).unlink(missing_ok=True)
    for where, _dirs, _files in os.walk(batch, topdown=False):
        try:
            os.rmdir(where)
        except OSError:
            pass
