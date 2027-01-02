"""
Photos whose file is no longer on the disk.

Everything the catalog holds on such a photo, in every table that has a row for
it, is packed into one row of ``missing_photos`` and taken out of the tables. So
it is gone from every grid, search, person and count without any of them having
to ask, and nothing said about it is lost: when a file of that name is back in
that folder, the rows are put back as they were.

Noticed when a folder is indexed (catalog.service.index_folder), which is when
it is opened. Only files missing from a folder that could be read, with photos
still in it, are taken for gone: a folder or a drive that is not there says
nothing about its photos.
"""

from __future__ import annotations

import base64
import json
from datetime import datetime
from typing import Iterable

# Not packed as they are: what is asked of an export now (it cannot be met), work
# waiting on the file, and the two that refer to rows of other tables, which are
# packed by name.
_APART = {"missing_photos", "export_basket", "thumbnail_jobs",
          "photo_tags", "photo_set_members"}


def _tables(conn) -> dict[str, list[str]]:
    """Every table with a row per photograph, and its columns."""
    out = {}
    for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
        columns = [r[1] for r in conn.execute(f'PRAGMA table_info("{name}")')]
        if "filepath" in columns and name not in _APART:
            out[name] = columns
    return out


def _pack(value):
    return {"b64": base64.b64encode(value).decode()} if isinstance(value, bytes) else value


def _unpack(value):
    return base64.b64decode(value["b64"]) if isinstance(value, dict) else value


def in_folder(db, folder: str) -> list[str]:
    """The missing photos of ``folder``."""
    with db._connect() as conn:
        return [r[0] for r in conn.execute("SELECT filepath FROM missing_photos WHERE folder = ?", (folder,))]


def put_away(db, filepaths: Iterable[str]) -> int:
    """Take these photos out of the library, keeping all that is known of them.
    One transaction: a photo is in the library or put away, never half of each."""
    done = 0
    with db._connect() as conn:
        tables = _tables(conn)
        for fp in filepaths:
            photo = conn.execute("SELECT folder FROM photos WHERE filepath = ?", (fp,)).fetchone()
            if photo is None:
                continue
            rows = {}
            for table, columns in tables.items():
                # A row's own number is not kept: it may have been given out again.
                keep = [c for c in columns if c != "id"]
                found = conn.execute(f'SELECT {", ".join(keep)} FROM "{table}" WHERE filepath = ?', (fp,)).fetchall()
                if found:
                    rows[table] = [{c: _pack(r[c]) for c in keep} for r in found]
            about = {
                "rows": rows,
                "tags": [dict(r) for r in conn.execute(
                    "SELECT t.name, t.kind, pt.added_at FROM photo_tags pt JOIN tags t ON t.id = pt.tag_id "
                    "WHERE pt.filepath = ?", (fp,))],
                # Who each group of faces was: its number alone could be someone else's by then.
                "people": {str(r["id"]): r["name"] for r in conn.execute(
                    "SELECT id, name FROM person_clusters WHERE id IN "
                    "(SELECT cluster_id FROM photo_faces WHERE filepath = ?)", (fp,))},
            }
            member = conn.execute(
                "SELECT m.set_id, m.position, s.cover, s.created_at FROM photo_set_members m "
                "JOIN photo_sets s ON s.id = m.set_id WHERE m.filepath = ?", (fp,)).fetchone()
            if member:
                about["set"] = {"id": member["set_id"], "position": member["position"],
                                "cover": member["cover"] == fp, "created_at": member["created_at"]}
            conn.execute("INSERT OR REPLACE INTO missing_photos (filepath, folder, noticed_at, about) "
                         "VALUES (?, ?, ?, ?)", (fp, photo["folder"], datetime.now().isoformat(), json.dumps(about)))
            for table in [*tables, "photo_tags", "photo_set_members", "export_basket"]:
                conn.execute(f'DELETE FROM "{table}" WHERE filepath = ?', (fp,))
            if member and member["cover"] == fp:
                conn.execute(
                    "UPDATE photo_sets SET cover = COALESCE((SELECT filepath FROM photo_set_members "
                    "WHERE set_id = ? ORDER BY position LIMIT 1), cover) WHERE id = ?",
                    (member["set_id"], member["set_id"]))
            done += 1
    return done


def bring_back(db, filepaths: Iterable[str]) -> int:
    """Put these photos back in the library as they were put away."""
    done = 0
    with db._connect() as conn:
        tables = _tables(conn)
        for fp in filepaths:
            kept = conn.execute("SELECT about FROM missing_photos WHERE filepath = ?", (fp,)).fetchone()
            if kept is None:
                continue
            about = json.loads(kept["about"])
            people = about.get("people", {})
            for table, rows in about["rows"].items():
                for row in rows:
                    row = {c: _unpack(v) for c, v in row.items() if c in tables.get(table, ())}
                    if not row:
                        continue                 # a table this version no longer has
                    if table == "photo_faces" and row.get("cluster_id"):
                        now = conn.execute("SELECT name FROM person_clusters WHERE id = ?",
                                           (row["cluster_id"],)).fetchone()
                        if now is None or now["name"] != people.get(str(row["cluster_id"])):
                            row["cluster_id"] = 0        # to be grouped again
                    conn.execute(f'INSERT OR IGNORE INTO "{table}" ({", ".join(row)}) '
                                 f'VALUES ({", ".join("?" * len(row))})', list(row.values()))
            for tag in about.get("tags", []):
                conn.execute("INSERT OR IGNORE INTO tags (name, kind, created_at) VALUES (?, ?, ?)",
                             (tag["name"], tag["kind"], datetime.now().isoformat()))
                conn.execute("INSERT OR IGNORE INTO photo_tags (filepath, tag_id, added_at) "
                             "SELECT ?, id, ? FROM tags WHERE name = ?", (fp, tag["added_at"], tag["name"]))
            place = about.get("set")
            if place and conn.execute("SELECT 1 FROM photo_sets WHERE id = ? AND created_at IS ?",
                                      (place["id"], place["created_at"])).fetchone():
                conn.execute("INSERT OR IGNORE INTO photo_set_members (filepath, set_id, position) VALUES (?, ?, ?)",
                             (fp, place["id"], place["position"]))
                if place["cover"]:
                    conn.execute("UPDATE photo_sets SET cover = ? WHERE id = ?", (fp, place["id"]))
            conn.execute("DELETE FROM missing_photos WHERE filepath = ?", (fp,))
            done += 1
    return done
