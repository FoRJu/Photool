"""
Sets: several frames that are one photograph in the making.

A bracket is the clearest case. A camera's exposure bracket is three frames of
one moment at three exposures, meant to be merged; a style bracket (Ricoh's
effect or contrast bracket) is one exposure written out three times, with the
same raw data in every file and only the camera's own rendering inside each one
told apart. A panorama sweep is a dozen frames meant to become one picture.
Shown one frame at a time, each of these is a run of near-repeats to wade
through, rated three times over, and an easy place to keep one frame and lose
the two it needed.

So a set is drawn as one tile in the grid, the way a RAW and its JPEG already
are, and is culled as one: a star, pick, reject or label given to any frame of
a set is given to every frame of it (:func:`members_of` is what the catalog's
rating calls ask). Opening the set shows its frames.

Two kinds of set:

* **From the camera.** Frames the camera marked as one bracket, read from its
  own maker notes (:func:`read_mark`), never guessed from how alike they look.
  They are found again whenever a folder is looked at (:func:`scan_folder`);
  each file is read once, at the size it had.
* **Found sweeps.** A panorama sweep has no mark the camera writes, but it
  has a shape (:func:`find_sweeps`): a run of frames from one camera at the
  same shutter, aperture and focal length, a second or two apart, each
  overlapping the one before and moved from it. The overlap is what tells a
  sweep from a burst (the same view again) and from a walk with the camera
  set to manual (no overlap); it is measured on the grid thumbnails, once a
  pair. These are kept and let go like the camera's own.
* **By hand.** Frames the person put together. These are kept until the
  person breaks them up, and a frame in one is left out of the found sets.

Sets live in the catalog only. The camera's are read again from the files if
the catalog is rebuilt; a set made by hand is not, yet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

# What a set is for, as the grid names it.
KINDS = ("exposure", "style", "focus", "pano", "other")

# The tags read from each file. ``#`` asks exiftool for the number rather than
# its printed form ("1/320" would be a string to parse again).
TAGS = [
    "Ricoh:AutoBracketing", "Ricoh:ImageEffects", "Ricoh:Contrast", "Ricoh:WBBracketShotNumber",
    "Canon:AutoExposureBracketing", "Canon:BracketMode", "Canon:BracketShotNumber",
    "Canon:BracketValue", "Canon:FocusBracketing", "Canon:PictureStyle",
    "ExposureTime#", "FNumber#", "ISO#", "ExposureCompensation#",
    "DateTimeOriginal", "SubSecTimeOriginal", "FocalLength#",
]

# How far apart two frames of one bracket may be. A camera fires a bracket
# within a second or two; a longer pause is the photographer, starting again.
MAX_GAP_SECONDS = 5.0
# A camera's longest bracket. Past this, it is two brackets shot back to back.
MAX_FRAMES = 9


@dataclass
class Mark:
    """What one file says about the bracket it belongs to."""

    kind: str               # one of KINDS
    value: str              # what this frame varies by, for a person: "+2", "Retro"
    key: str                # what tells two frames of a set apart; a repeat starts a new set
    shot: Optional[int] = None  # the camera's frame number within the bracket, when it writes one
    ev: Optional[float] = None  # the exposure, for picking the middle frame


@dataclass
class Frame:
    """One file, in the order it was shot, with its mark (or none)."""

    filepath: str
    time: Optional[float]   # seconds, comparable within a folder
    mark: Optional[Mark]
    camera: str = ""


@dataclass
class SweepFrame:
    """One file that could be a frame of a sweep."""

    filepath: str
    time: Optional[float]
    camera: str
    settings: str           # shutter|aperture|focal length; "" when not all known


@dataclass
class FoundSet:
    kind: str
    members: list = field(default_factory=list)   # Frames, in shot order

    @property
    def cover(self) -> str:
        """The frame the tile shows: for an exposure bracket the middle
        exposure (the camera's own metering), otherwise the first frame."""
        if self.kind == "exposure":
            evs = [(m.mark.ev, i) for i, m in enumerate(self.members) if m.mark and m.mark.ev is not None]
            if len(evs) == len(self.members):
                ordered = sorted(evs)
                return self.members[ordered[len(ordered) // 2][1]].filepath
        return self.members[0].filepath


# ── Reading the camera's marks ───────────────────────────────────────

def _num(value) -> Optional[float]:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def exposure_value(entry: dict) -> Optional[float]:
    """The light a frame took in, in stops, from its shutter, aperture and ISO.

    Not the exposure compensation the file names: a camera in manual mode
    writes 0 there for every frame of a bracket, while the frames still differ.
    """
    t, n, iso = _num(entry.get("ExposureTime")), _num(entry.get("FNumber")), _num(entry.get("ISO"))
    if not t or not n or t <= 0 or n <= 0:
        return None
    return math.log2(t / (n * n)) + math.log2((iso or 100) / 100)


def _stops(ev: Optional[float], comp) -> str:
    c = _num(comp)
    if c is None:
        return ""
    if abs(c) < 0.05:
        return "0"
    return f"{c:+.1f}".replace(".0", "")


def read_mark(entry: dict) -> Optional[Mark]:
    """The bracket a file belongs to, from its maker notes; None when it is
    not part of one (or the camera does not say)."""
    ev = exposure_value(entry)
    ev_key = f"{ev:.1f}" if ev is not None else ""

    ricoh = str(entry.get("AutoBracketing") or "").strip()
    if ricoh and ricoh.lower() != "off":
        kind = ricoh.lower()
        if kind in ("ae", "auto exposure", "exposure"):
            return Mark("exposure", _stops(ev, entry.get("ExposureCompensation")), ev_key, None, ev)
        if kind in ("effect", "image effect"):
            effect = str(entry.get("ImageEffects") or "").strip()
            return Mark("style", effect, f"effect:{effect}", None, ev)
        if kind == "contrast":
            contrast = str(entry.get("Contrast") or "").strip()
            return Mark("style", f"contrast {contrast}", f"contrast:{contrast}", None, ev)
        if kind in ("wb", "white balance"):
            shot = _int(entry.get("WBBracketShotNumber"))
            return Mark("style", f"white balance {shot or ''}".strip(), f"wb:{shot}", shot, ev)
        return Mark("other", ricoh, f"{kind}:{ev_key}", None, ev)

    mode = str(entry.get("BracketMode") or "").strip()
    aeb = str(entry.get("AutoExposureBracketing") or "").strip().lower()
    shot = _int(entry.get("BracketShotNumber"))
    if mode.upper() == "AEB" or aeb == "on":
        return Mark("exposure", _stops(ev, entry.get("BracketValue") or entry.get("ExposureCompensation")),
                    ev_key or f"shot:{shot}", shot, ev)
    if mode.upper() == "WB":
        return Mark("style", f"white balance {shot or ''}".strip(), f"wb:{shot}", shot, ev)
    if mode and mode.lower() != "off":
        return Mark("other", mode, f"{mode}:{shot}:{ev_key}", shot, ev)

    focus = str(entry.get("FocusBracketing") or "").strip().lower()
    if focus in ("on", "enable", "enabled"):
        return Mark("focus", "", f"focus:{entry.get('SubSecTimeOriginal')}:{entry.get('DateTimeOriginal')}", None, ev)
    return None


def _int(value) -> Optional[int]:
    f = _num(value)
    return int(f) if f is not None and f > 0 else None


def shot_settings(entry: dict) -> str:
    """What a sweep keeps the same from frame to frame: the shutter, the
    aperture and the focal length (not the ISO, which an automatic ISO moves
    in manual mode). "" when any of them is not known."""
    t, n, f = _num(entry.get("ExposureTime")), _num(entry.get("FNumber")), _num(entry.get("FocalLength"))
    if not t or not n or not f:
        return ""
    return f"{t:.6g}|{n:.3g}|{f:.4g}"


def shot_time(entry: dict) -> Optional[float]:
    """When a frame was taken, in seconds, to the fraction its camera writes."""
    raw = str(entry.get("DateTimeOriginal") or "").strip()
    try:
        when = datetime.strptime(raw[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    sub = str(entry.get("SubSecTimeOriginal") or "").strip()
    frac = float(f"0.{sub}") if sub.isdigit() else 0.0
    return when.timestamp() + frac


# ── Grouping ─────────────────────────────────────────────────────────

def group(frames: Iterable[Frame]) -> list[FoundSet]:
    """The brackets in a run of frames, in shot order.

    A frame joins the set before it when both carry the same kind of mark from
    the same camera, it follows within :data:`MAX_GAP_SECONDS`, and it is not a
    repeat: a value the set already holds (a second "-2", a second "Retro"), or
    a camera frame number no later than the last, means the camera has started
    the next bracket. A set of one frame is not a set.
    """
    out: list[FoundSet] = []
    current: Optional[FoundSet] = None
    keys: set = set()
    for f in frames:
        m = f.mark
        joins = (
            current is not None and m is not None
            and m.kind == current.kind
            and f.camera == current.members[-1].camera
            and len(current.members) < MAX_FRAMES
            and m.key not in keys
            and _close(current.members[-1].time, f.time)
            and not (m.shot is not None and current.members[-1].mark.shot is not None
                     and m.shot <= current.members[-1].mark.shot)
        )
        if joins:
            current.members.append(f)
            keys.add(m.key)
            continue
        if current is not None and len(current.members) > 1:
            out.append(current)
        current, keys = (FoundSet(m.kind, [f]), {m.key}) if m is not None else (None, set())
    if current is not None and len(current.members) > 1:
        out.append(current)
    return out


def _close(a: Optional[float], b: Optional[float]) -> bool:
    return a is not None and b is not None and 0 <= b - a <= MAX_GAP_SECONDS


# ── The catalog ──────────────────────────────────────────────────────

def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def stored_marks(db, folder: str) -> dict[str, tuple[int, Optional[Mark], Optional[float], Optional[str]]]:
    """Each file of ``folder`` already read: (its size then, its mark, its time,
    its settings; None when read before settings were)."""
    with db._connect() as conn:
        rows = conn.execute(
            "SELECT m.* FROM bracket_marks m JOIN photos p ON p.filepath = m.filepath WHERE p.folder = ?",
            (folder,)).fetchall()
    out = {}
    for r in rows:
        mark = Mark(r["kind"], r["value"], r["mark_key"], r["shot"], r["ev"]) if r["kind"] else None
        out[r["filepath"]] = (r["source_size"], mark, r["shot_time"], r["settings"])
    return out


def store_marks(db, read: dict[str, tuple[int, Optional[Mark], Optional[float], str]]) -> None:
    if not read:
        return
    with db._connect() as conn:
        conn.executemany(
            """INSERT OR REPLACE INTO bracket_marks
               (filepath, source_size, kind, value, mark_key, shot, ev, shot_time, settings, read_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [(fp, size, m.kind if m else "", m.value if m else "", m.key if m else "",
              m.shot if m else None, m.ev if m else None, t, settings, _now())
             for fp, (size, m, t, settings) in read.items()])


def scan_folder(db, library_root, folder: str, reader=None, overlap=None) -> dict:
    """Read the bracket marks of every file in ``folder`` not read at its
    present size, and make the camera's sets again from them.

    ``reader(paths, tags) -> {str(path): entry}`` reads the tags (exiftool by
    default; a test passes its own). ``overlap(first, second) -> (verdict,
    shift)`` says how two frames overlap (see :func:`overlap_of`); without it
    sweeps are not looked for. Answers how many files were read and how many
    camera sets the folder holds, and whether its sets changed.
    """
    if reader is None:
        from thumbnails.extract import _batch_extract_exif as reader  # noqa: N813

    root = Path(library_root)
    with db._connect() as conn:
        photos = conn.execute(
            "SELECT filepath, file_size, camera, extension FROM photos WHERE folder = ? ORDER BY filepath",
            (folder,)).fetchall()
    known = stored_marks(db, folder)
    from config import is_video
    todo = [r for r in photos
            if not is_video(r["extension"])
            and (r["filepath"] not in known or known[r["filepath"]][0] != r["file_size"]
                 or known[r["filepath"]][3] is None)]
    read: dict = {}
    if todo:
        entries = reader([root / r["filepath"] for r in todo], TAGS) or {}
        for r in todo:
            entry = entries.get(str(root / r["filepath"]))
            if entry is None:
                continue   # not read this time (exiftool missing or the batch failed): ask again later
            read[r["filepath"]] = (r["file_size"], read_mark(entry), shot_time(entry), shot_settings(entry))
        store_marks(db, read)
        known.update(read)

    cameras = {r["filepath"]: r["camera"] for r in photos}
    # A merge carries its frame's time but is no frame of a bracket: between
    # the frames, it would break the run.
    merges = _merges(db, folder)
    frames = [Frame(fp, t, m, cameras.get(fp, "")) for fp, (_, m, t, _s) in known.items()
              if fp in cameras and fp not in merges]
    # A JPEG beside its RAW carries the same mark and the same moment; the grid
    # already shows the pair as one photo, so only one of them is grouped.
    frames = _one_per_pair(frames)
    frames.sort(key=lambda f: (f.time if f.time is not None else math.inf, f.filepath))
    found = group(frames)
    if overlap is not None:
        bracketed = {m.filepath for s in found for m in s.members}
        taken = _taken_by_hand(db, folder)
        candidates = [SweepFrame(f.filepath, f.time, f.camera, known[f.filepath][3] or "")
                      for f in frames if f.filepath not in bracketed and f.filepath not in taken]
        found += find_sweeps(candidates, _remembered(db, overlap))
    changed = replace_camera_sets(db, folder, found)
    return {"folder": folder, "read": len(read), "sets": len(found), "changed": changed}


# ── Sweeps ───────────────────────────────────────────────────────────

# How far apart two frames of a sweep may be: the photographer turns and holds
# still between frames, a second or two, and pauses longer between rows.
SWEEP_MAX_GAP = 10.0
# A burst fires faster than anyone turns a camera: a run whose frames come
# quicker than this, on the whole, is a burst following something that moved.
SWEEP_MIN_GAP = 0.4
SWEEP_MIN_FRAMES = 3
# How far the second frame of a pair moved, as a share of the frame. Frames of
# real sweeps (an R6 at 24 mm, by hand) moved 0.20-0.75; a subject framed
# again, a little to one side, 0.08-0.15; a burst, under 0.08.
SWEEP_MIN_SHIFT = 0.18
# How many frames of a run a frame that does not overlap the last one is tried
# against: the first frame of a new row overlaps the start of the row before,
# not the end of it.
SWEEP_ROW_LOOKBACK = 40
# Matches a pair needs to count as overlapping.
SWEEP_MIN_INLIERS = 20


def find_sweeps(frames: list[SweepFrame], overlap) -> list[FoundSet]:
    """The sweeps in ``frames`` (in shot order): runs of at least
    SWEEP_MIN_FRAMES from one camera at the same settings, each within
    SWEEP_MAX_GAP of the one before and overlapping it, moved
    (``overlap(first, second)`` answers ``(verdict, shift)``; it is asked only
    about pairs that could be in a sweep). A frame that does not overlap the
    last of the run at all but does overlap an earlier one starts the run's
    next row; one that hardly moved from the last ends the run. A run that
    comes faster than SWEEP_MIN_GAP a frame is a burst, not a sweep.

    Each camera is followed on its own: with two cameras in hand, a frame
    from the other one falls between two frames of a sweep and must not end it."""
    by_camera: dict[str, list[SweepFrame]] = {}
    for f in frames:
        by_camera.setdefault(f.camera, []).append(f)
    out: list[FoundSet] = []
    for own in by_camera.values():
        out += _sweeps_of(own, overlap)
    out.sort(key=lambda s: (s.members[0].time if s.members[0].time is not None else math.inf,
                            s.members[0].filepath))
    return out


def _sweeps_of(frames: list[SweepFrame], overlap) -> list[FoundSet]:
    """find_sweeps for the frames of one camera."""
    out: list[FoundSet] = []
    run: list[SweepFrame] = []

    def close_run():
        if len(run) >= SWEEP_MIN_FRAMES:
            gaps = sorted(b.time - a.time for a, b in zip(run, run[1:]))
            if gaps[len(gaps) // 2] >= SWEEP_MIN_GAP:
                out.append(FoundSet("pano", [Frame(f.filepath, f.time, None, f.camera) for f in run]))

    for f in frames:
        prev = run[-1] if run else None
        could = (
            prev is not None and f.settings and f.settings == prev.settings
            and prev.time is not None and f.time is not None and 0 <= f.time - prev.time <= SWEEP_MAX_GAP
        )
        verdict = overlap(prev.filepath, f.filepath)[0] if could else None
        joins = verdict == "moved"
        if verdict == "apart" and len(run) >= 2:
            # A new row: it meets an earlier frame of the run, not the last.
            # (Not a frame that hardly moved from the last: that is the same
            # view again, someone framing it once more, and ends the run.)
            earlier = run[-2::-1][:SWEEP_ROW_LOOKBACK]
            joins = any(overlap(r.filepath, f.filepath)[0] == "moved" for r in earlier)
        if joins:
            run.append(f)
            continue
        close_run()
        run = [f] if f.settings and f.time is not None else []
    close_run()
    return out


def _remembered(db, overlap):
    """``overlap``, with each pair's answer kept in the catalog, so a folder
    looked at again does not match its frames again."""
    def ask(first: str, second: str):
        with db._connect() as conn:
            row = conn.execute("SELECT verdict, shift FROM sweep_pairs WHERE first = ? AND second = ?",
                               (first, second)).fetchone()
        if row is not None:
            return row["verdict"], row["shift"]
        verdict, shift = overlap(first, second)
        if verdict is not None:          # None: not known this time (no thumbnail yet); ask again later
            with db._connect() as conn:
                conn.execute("INSERT OR REPLACE INTO sweep_pairs (first, second, verdict, shift, read_at) "
                             "VALUES (?, ?, ?, ?, ?)", (first, second, verdict, shift, _now()))
        return verdict, shift
    return ask


def _taken_by_hand(db, folder: str) -> set[str]:
    with db._connect() as conn:
        taken = {r[0] for r in conn.execute(
            """SELECT m.filepath FROM photo_set_members m JOIN photo_sets s ON s.id = m.set_id
               WHERE s.folder = ? AND s.source = 'hand'""", (folder,))}
        taken |= {r[0] for r in conn.execute(
            """SELECT r.filepath FROM bracket_marks_released r JOIN photos p ON p.filepath = r.filepath
               WHERE p.folder = ?""", (folder,))}
    return taken


def overlap_of(first, second) -> tuple[Optional[str], Optional[float]]:
    """How two pictures (8-bit, any size) overlap: ``("moved", shift)`` when
    one is the other moved by ``shift`` of the frame, ``("same", shift)`` when
    it hardly moved, ``("apart", None)`` when they do not overlap."""
    import cv2
    import numpy as np

    def gray(img):
        img = np.asarray(img)
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img

    a, b = gray(first), gray(second)
    if (a.shape[0] > a.shape[1]) != (b.shape[0] > b.shape[1]):
        return "apart", None     # one upright, one on its side: a sweep keeps its frames' way up
    sift = cv2.SIFT_create(nfeatures=1500)
    ka, da = sift.detectAndCompute(a, None)
    kb, db_ = sift.detectAndCompute(b, None)
    if da is None or db_ is None or len(ka) < SWEEP_MIN_INLIERS or len(kb) < SWEEP_MIN_INLIERS:
        return "apart", None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db_, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < SWEEP_MIN_INLIERS:
        return "apart", None
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    h, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if h is None or int(inliers.sum()) < SWEEP_MIN_INLIERS:
        return "apart", None
    height, width = a.shape[:2]
    centre = np.float32([[[width / 2, height / 2]]])
    moved = cv2.perspectiveTransform(centre, h)[0, 0]
    shift = float(max(abs(moved[0] - width / 2) / width, abs(moved[1] - height / 2) / height))
    return ("moved" if shift >= SWEEP_MIN_SHIFT else "same"), round(shift, 3)


def _merges(db, folder: str) -> set[str]:
    """The files of ``folder`` that are some set's merge (or named as one)."""
    with db._connect() as conn:
        rows = conn.execute(
            """SELECT p.filepath FROM photos p LEFT JOIN photo_set_members m ON m.filepath = p.filepath
               WHERE p.folder = ? AND (m.position < 0 OR LOWER(p.filename) LIKE '%-hdr.tif'
                                       OR LOWER(p.filename) LIKE '%-pano.tif'
                                       OR LOWER(p.filename) LIKE '%-planet.tif')""",
            (folder,)).fetchall()
    return {r[0] for r in rows}


def _one_per_pair(frames: list[Frame]) -> list[Frame]:
    raw_first = {}
    for f in frames:
        stem = f.filepath.rsplit(".", 1)[0]
        ext = f.filepath.rsplit(".", 1)[-1].lower()
        have = raw_first.get(stem)
        if have is None or (have.filepath.rsplit(".", 1)[-1].lower() in ("jpg", "jpeg") and ext not in ("jpg", "jpeg")):
            raw_first[stem] = f
    return list(raw_first.values())


def replace_camera_sets(db, folder: str, found: list[FoundSet]) -> bool:
    """Make the folder's camera sets ``found``, keeping a set that has not
    changed (its id, and a cover the person chose) and leaving every frame
    that is in a set made by hand, or was let go from a set, where it is."""
    with db._connect() as conn:
        hand = {r[0] for r in conn.execute(
            """SELECT m.filepath FROM photo_set_members m JOIN photo_sets s ON s.id = m.set_id
               WHERE s.folder = ? AND s.source = 'hand'""", (folder,))}
        hand |= {r[0] for r in conn.execute(
            """SELECT r.filepath FROM bracket_marks_released r JOIN photos p ON p.filepath = r.filepath
               WHERE p.folder = ?""", (folder,))}
        old = {}
        for r in conn.execute(
                """SELECT s.id, s.kind, s.cover, m.filepath FROM photo_sets s
                   JOIN photo_set_members m ON m.set_id = s.id
                   WHERE s.folder = ? AND s.source = 'camera' AND m.position >= 0
                   ORDER BY s.id, m.position""", (folder,)):
            old.setdefault(r["id"], {"kind": r["kind"], "cover": r["cover"], "members": []})["members"].append(r["filepath"])
        by_members = {tuple(v["members"]): (k, v) for k, v in old.items()}
        merged = {r[0]: r[1] for r in conn.execute(
            """SELECT m.set_id, m.filepath FROM photo_set_members m JOIN photo_sets s ON s.id = m.set_id
               WHERE s.folder = ? AND s.source = 'camera' AND m.position < 0""", (folder,))}

        wanted = []
        for s in found:
            members = [m.filepath for m in s.members if m.filepath not in hand]
            if len(members) > 1:
                wanted.append((s.kind, members, s.cover if s.cover in members else members[0]))

        keep = set()
        changed = False
        for kind, members, cover in wanted:
            hit = by_members.get(tuple(members))
            if hit and hit[1]["kind"] == kind:
                keep.add(hit[0])
                continue
            changed = True
            cur = conn.execute(
                "INSERT INTO photo_sets (folder, kind, source, cover, created_at) VALUES (?, ?, 'camera', ?, ?)",
                (folder, kind, cover, _now()))
            set_id = cur.lastrowid
            conn.execute(f"DELETE FROM photo_set_members WHERE filepath IN ({','.join('?' * len(members))})", members)
            conn.executemany(
                "INSERT INTO photo_set_members (filepath, set_id, position) VALUES (?, ?, ?)",
                [(fp, set_id, i) for i, fp in enumerate(members)])
            # A set found again with a frame more or less keeps the merge made of
            # the set it replaces (the person can merge it again).
            for old_id, merge in list(merged.items()):
                if old_id not in keep and len(set(old[old_id]["members"]) & set(members)) >= 2:
                    conn.execute("DELETE FROM photo_set_members WHERE filepath = ?", (merge,))
                    conn.execute("INSERT INTO photo_set_members (filepath, set_id, position) VALUES (?, ?, ?)",
                                 (merge, set_id, MERGED))
                    conn.execute("UPDATE photo_sets SET cover = ? WHERE id = ?", (merge, set_id))
                    del merged[old_id]
                    break
        stale = [k for k in old if k not in keep]
        if stale:
            changed = True
            marks = ",".join("?" * len(stale))
            conn.execute(f"DELETE FROM photo_set_members WHERE set_id IN ({marks})", stale)
            conn.execute(f"DELETE FROM photo_sets WHERE id IN ({marks})", stale)
        _drop_empty(conn)
    return changed


def _drop_empty(conn) -> None:
    """A set left with fewer than two frames is no longer a set."""
    thin = [r[0] for r in conn.execute(
        """SELECT s.id FROM photo_sets s LEFT JOIN photo_set_members m ON m.set_id = s.id AND m.position >= 0
           GROUP BY s.id HAVING COUNT(m.filepath) < 2""")]
    if thin:
        marks = ",".join("?" * len(thin))
        conn.execute(f"DELETE FROM photo_set_members WHERE set_id IN ({marks})", thin)
        conn.execute(f"DELETE FROM photo_sets WHERE id IN ({marks})", thin)


def make_set(db, filepaths: list[str], kind: str = "pano") -> Optional[dict]:
    """Put frames together by hand, in the order given; the first is the cover.
    A frame already in a set leaves it. Answers the new set, or None when
    fewer than two of the frames are in the catalog."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    with db._connect() as conn:
        canon = [_canonical(conn, p) for p in filepaths]
        members = list(dict.fromkeys(c[0] for c in canon if c))
        folder_of = {c[0]: c[1] for c in canon if c}
        if len(members) < 2:
            return None
        conn.execute(f"DELETE FROM photo_set_members WHERE filepath IN ({','.join('?' * len(members))})", members)
        cur = conn.execute(
            "INSERT INTO photo_sets (folder, kind, source, cover, created_at) VALUES (?, ?, 'hand', ?, ?)",
            (folder_of[members[0]], kind, members[0], _now()))
        set_id = cur.lastrowid
        conn.executemany("INSERT INTO photo_set_members (filepath, set_id, position) VALUES (?, ?, ?)",
                         [(fp, set_id, i) for i, fp in enumerate(members)])
        _drop_empty(conn)
    return get_set(db, set_id)


def break_set(db, set_id: int) -> bool:
    """Undo a set: its frames go back to being photos of their own. A camera
    set broken up stays broken: its frames are remembered as let go, and the
    next scan leaves them out rather than finding the bracket again."""
    with db._connect() as conn:
        row = conn.execute("SELECT id, source FROM photo_sets WHERE id = ?", (set_id,)).fetchone()
        if row is None:
            return False
        if row["source"] == "camera":
            conn.executemany(
                "INSERT OR REPLACE INTO bracket_marks_released (filepath) VALUES (?)",
                [(r[0],) for r in conn.execute("SELECT filepath FROM photo_set_members WHERE set_id = ?", (set_id,))])
        conn.execute("DELETE FROM photo_set_members WHERE set_id = ?", (set_id,))
        conn.execute("DELETE FROM photo_sets WHERE id = ?", (set_id,))
    return True


def _canonical(conn, filepath: str) -> Optional[tuple[str, str]]:
    """The file of a RAW+JPEG pair that stands for it in a set (the RAW, as
    the scan picks), and its folder; None for a file not in the catalog."""
    row = conn.execute("SELECT folder, base_name FROM photos WHERE filepath = ?", (filepath,)).fetchone()
    if row is None:
        return None
    files = [r[0] for r in conn.execute(
        "SELECT filepath FROM photos WHERE folder = ? AND base_name = ? ORDER BY filepath",
        (row["folder"], row["base_name"]))]
    raws = [f for f in files if f.rsplit(".", 1)[-1].lower() not in ("jpg", "jpeg")]
    return (raws or files or [filepath])[0], row["folder"]


def set_cover(db, set_id: int, filepath: str) -> bool:
    with db._connect() as conn:
        canon = _canonical(conn, filepath)
        filepath = canon[0] if canon else filepath
        hit = conn.execute("SELECT 1 FROM photo_set_members WHERE set_id = ? AND filepath = ?",
                           (set_id, filepath)).fetchone()
        if hit is None:
            return False
        conn.execute("UPDATE photo_sets SET cover = ? WHERE id = ?", (filepath, set_id))
    return True


def get_set(db, set_id: int) -> Optional[dict]:
    with db._connect() as conn:
        s = conn.execute("SELECT * FROM photo_sets WHERE id = ?", (set_id,)).fetchone()
        if s is None:
            return None
        members = conn.execute(
            """SELECT m.filepath, m.position, b.value FROM photo_set_members m
               LEFT JOIN bracket_marks b ON b.filepath = m.filepath
               WHERE m.set_id = ? ORDER BY m.position""", (set_id,)).fetchall()
    return {"id": s["id"], "folder": s["folder"], "kind": s["kind"], "source": s["source"],
            "cover": s["cover"], "merged": next((r["filepath"] for r in members if r["position"] < 0), ""),
            "members": [{"filepath": r["filepath"], "value": _value(r["value"], r["position"], s["kind"])}
                        for r in members if r["position"] >= 0]}


def sets_in_folder(db, folder: str) -> dict[str, dict]:
    """Each file of ``folder`` that is in a set, with what the grid needs to
    draw it: the set's id, kind and size, the cover, this frame's place in it
    and what it varies by. A set holds one file of a RAW+JPEG pair; the other
    file answers for it too, since the grid may be showing either."""
    with db._connect() as conn:
        rows = conn.execute(
            """SELECT p2.filepath, m.filepath AS member, m.position, s.id, s.kind, s.source, s.cover, s.geometry,
                      (SELECT COUNT(*) FROM photo_set_members c WHERE c.set_id = s.id AND c.position >= 0) AS size,
                      b.value
               FROM photo_sets s JOIN photo_set_members m ON m.set_id = s.id
               JOIN photos p ON p.filepath = m.filepath
               JOIN photos p2 ON p2.folder = p.folder AND p2.base_name = p.base_name
               LEFT JOIN bracket_marks b ON b.filepath = m.filepath
               WHERE s.folder = ?""", (folder,)).fetchall()
    import json

    out = {}
    shapes: dict[int, tuple[str, bool]] = {}
    for r in rows:
        if r["id"] not in shapes:
            projection, planet = "", False
            if r["geometry"]:
                try:
                    from adjust.pano import closes_circle

                    geometry = json.loads(r["geometry"])
                    projection, planet = geometry.get("projection", ""), closes_circle(geometry)
                except (ValueError, KeyError, TypeError):
                    pass
            shapes[r["id"]] = (projection, planet)
        projection, planet = shapes[r["id"]]
        merged = r["position"] < 0
        out[r["filepath"]] = {
            "id": r["id"], "kind": r["kind"], "source": r["source"], "size": r["size"],
            "cover": r["member"] == r["cover"], "position": r["position"],
            "value": _value(r["value"], r["position"], r["kind"], projection), "merged": merged,
            "planet": merged and planet,
        }
    return out


def members_of(db, filepath: str) -> list[str]:
    """Every file of the set ``filepath`` is in (itself, and both files of a
    RAW+JPEG pair, included), or just ``filepath`` when it is in none."""
    with db._connect() as conn:
        rows = conn.execute(
            """SELECT DISTINCT q2.filepath FROM photos q
               JOIN photos q1 ON q1.folder = q.folder AND q1.base_name = q.base_name
               JOIN photo_set_members m ON m.filepath = q1.filepath
               JOIN photo_set_members o ON o.set_id = m.set_id
               JOIN photos p ON p.filepath = o.filepath
               JOIN photos q2 ON q2.folder = p.folder AND q2.base_name = p.base_name
               WHERE q.filepath = ? ORDER BY o.position, q2.filepath""", (filepath,)).fetchall()
    return [r[0] for r in rows] or [filepath]


def hidden_members(db, folder: str) -> set[str]:
    """The files of ``folder``'s sets that are not their set's cover: what
    a grid drawing each set as one tile leaves out."""
    return {fp for fp, s in sets_in_folder(db, folder).items() if not s["cover"]}


def fold(records: list, in_sets: dict[str, dict]) -> list:
    """``records`` (anything with a ``filepath`` and ``base_name``), in their
    order, with each set down to one photo: its cover (both files, for a
    RAW+JPEG pair) where the cover is among them, otherwise the first of its
    photos that is (a filter can leave the cover out, when frames were marked
    one by one before they became a set)."""
    with_cover = {in_sets[r.filepath]["id"] for r in records
                  if r.filepath in in_sets and in_sets[r.filepath]["cover"]}
    stand_in: dict = {}   # set id -> the base name standing for a set without its cover
    out = []
    for r in records:
        s = in_sets.get(r.filepath)
        if s is None:
            out.append(r)
        elif s["id"] in with_cover:
            if s["cover"]:
                out.append(r)
        elif stand_in.setdefault(s["id"], r.base_name) == r.base_name:
            out.append(r)
    return out



# ── A set's merge ────────────────────────────────────────────────────
#
# Merging a set (an HDR merge of an exposure bracket: catalog/hdr_merge.py)
# writes a new file beside its frames. The new file joins the set ahead of its
# frames (position -1) and becomes its cover: the set is still one tile, and it
# now shows the merge. Finding the camera's sets again leaves it there.

MERGED = -1


# The endings of the files a set is merged or stitched into (catalog/hdr_merge.py,
# catalog/pano_stitch.py), in lower case.
MERGE_SUFFIXES = ("-hdr.tif", "-pano.tif")
# A little planet drawn from a stitched sweep (catalog/pano_stitch.py): a photo
# of its own beside the set, named for its panorama, whose look it takes.
PLANET_SUFFIX = "-planet.tif"
LOOK_SUFFIXES = MERGE_SUFFIXES + (PLANET_SUFFIX,)


def _value(value: Optional[str], position: int, kind: str = "", projection: str = "") -> str:
    if position < 0:
        if kind != "pano":
            return "HDR"
        return f"stitched {projection}" if projection and projection != "spherical" else "stitched"
    return value or ""


def set_geometry(db, set_id: int, geometry: Optional[dict]) -> None:
    """Keep where set ``set_id``'s panorama lies on its projection."""
    import json

    with db._connect() as conn:
        conn.execute("UPDATE photo_sets SET geometry = ? WHERE id = ?",
                     (json.dumps(geometry) if geometry else None, set_id))


def geometry_of(db, set_id: int) -> Optional[dict]:
    import json

    with db._connect() as conn:
        row = conn.execute("SELECT geometry FROM photo_sets WHERE id = ?", (set_id,)).fetchone()
    try:
        return json.loads(row[0]) if row and row[0] else None
    except ValueError:
        return None


def merge_of(db, set_id: int) -> Optional[str]:
    """Set ``set_id``'s merge or panorama, None before it is made."""
    with db._connect() as conn:
        row = conn.execute("SELECT filepath FROM photo_set_members WHERE set_id = ? AND position < 0",
                           (set_id,)).fetchone()
    return row[0] if row else None


def attach_merge(db, set_id: int, filepath: str) -> None:
    """Make ``filepath`` (in the catalog already) the merge of set ``set_id``,
    and its cover, in place of an earlier merge."""
    with db._connect() as conn:
        conn.execute("DELETE FROM photo_set_members WHERE set_id = ? AND position < 0", (set_id,))
        conn.execute("DELETE FROM photo_set_members WHERE filepath = ?", (filepath,))
        conn.execute("INSERT INTO photo_set_members (filepath, set_id, position) VALUES (?, ?, ?)",
                     (filepath, set_id, MERGED))
        conn.execute("UPDATE photo_sets SET cover = ? WHERE id = ?", (filepath, set_id))


def bracket_frames(db, set_id: int) -> list[dict]:
    """A set's own frames (not its merge), in shot order, each with the light
    it took in (``ev``, None when it was not read)."""
    with db._connect() as conn:
        rows = conn.execute(
            """SELECT m.filepath, b.ev FROM photo_set_members m
               LEFT JOIN bracket_marks b ON b.filepath = m.filepath
               WHERE m.set_id = ? AND m.position >= 0 ORDER BY m.position""", (set_id,)).fetchall()
    return [{"filepath": r["filepath"], "ev": r["ev"]} for r in rows]


def merge_source(db, filepath: str) -> Optional[str]:
    """For a set's merge, the frame it was measured against: its middle
    exposure (the frame whose camera look it borrows); for a stitched sweep, its
    middle frame, and for a little planet, its panorama's. None for any other
    file."""
    if filepath.lower().endswith(PLANET_SUFFIX):
        filepath = filepath[:-len(PLANET_SUFFIX)] + "-PANO.tif"
    with db._connect() as conn:
        row = conn.execute(
            """SELECT m.set_id, s.kind FROM photo_set_members m JOIN photo_sets s ON s.id = m.set_id
               WHERE m.filepath = ? AND m.position < 0""", (filepath,)).fetchone()
    if row is None:
        return None
    if row["kind"] != "exposure":
        frames = bracket_frames(db, row["set_id"])
        return frames[len(frames) // 2]["filepath"] if frames else None
    frames = [f for f in bracket_frames(db, row["set_id"]) if f["ev"] is not None]
    if not frames:
        return None
    frames.sort(key=lambda f: f["ev"])
    return frames[len(frames) // 2]["filepath"]
