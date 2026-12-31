"""
The first run: a page in the browser that asks what config.yaml needs, so nobody
has to edit a file by hand.

    python first_run.py [--again]

serve.py starts this by itself when no library folder is set, waits for it, and
then starts Photool on the same port, so the browser tab carries on into the app.
``serve.py --setup`` (settings.bat) asks again later, with the current answers
filled in.

The page (first_run.html) goes through four things: the folder that holds the
photographs, the optional models and their licences, other devices, and starting
by itself. What comes out is an ordinary config.yaml, made from
config.example.yaml with its comments kept, still there to be edited by hand.

It lists this computer's folders and writes a file, so it answers only this
computer: it listens on the loopback address, refuses any other Host (a web page
whose name was pointed at 127.0.0.1), and asks for a header no other site's page
can send without permission.
"""

import json
import os
import re
import secrets
import shutil
import string
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Optional

from config import Config, load_config

BACKEND = Path(__file__).resolve().parent
PAGE = BACKEND / "first_run.html"
CONFIG = BACKEND / "config.yaml"
EXAMPLE = BACKEND / "config.example.yaml"
HEADER = "x-photool-setup"

# What the process says to serve.py when it ends.
DONE = 0             # config.yaml is written: start Photool
FAILED = 1
ELSEWHERE = 3        # another first-run page was already open; it was shown
RUNNING = 4          # written, but Photool is running: it needs a restart

COUNT_SECONDS = 1.5  # how long a folder is looked through for photographs
_CLOUD = ("onedrive", "dropbox", "google drive", "googledrive", "my drive", "icloud", "icloud drive")


# ── config.yaml ──────────────────────────────────────────────────────

def set_values(text: str, values: dict) -> str:
    """``text`` (a config.yaml) with top-level settings changed and everything
    else, comments included, as it was. A setting that is only there as a
    commented example is written in its place."""
    for key, value in values.items():
        line = f"{key}: {json.dumps(value, ensure_ascii=False)}"   # JSON scalars are YAML
        for pattern in (rf"^{key}:.*$", rf"^# ?{key}:.*$"):
            text, n = re.subn(pattern, lambda _m: line, text, count=1, flags=re.M)
            if n:
                break
        else:
            text = text.rstrip("\n") + f"\n\n{line}\n"
    return text


def write_config(values: dict, path: Path = CONFIG, example: Path = EXAMPLE) -> None:
    """Change ``values`` in the config, made from the example when there is none.
    Written beside it first, so a full disk cannot leave half a file."""
    source = path if path.is_file() else example
    text = set_values(source.read_text(encoding="utf-8-sig"), values)
    partial = path.with_suffix(".yaml.part")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


# ── Folders ──────────────────────────────────────────────────────────

def drives() -> list[str]:
    if os.name == "nt":
        import ctypes

        mask = ctypes.windll.kernel32.GetLogicalDrives()
        return [f"{c}:/" for i, c in enumerate(string.ascii_uppercase) if mask >> i & 1]
    found = ["/"]
    for place in (Path("/Volumes"), Path("/media") / Path.home().name, Path("/run/media") / Path.home().name):
        if place.is_dir():
            found += [p.as_posix() for p in sorted(place.iterdir()) if p.is_dir()]
    return found


def pictures_folder() -> Path:
    """The person's Pictures folder, which Windows may have moved (into OneDrive)."""
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as key:
                return Path(os.path.expandvars(winreg.QueryValueEx(key, "My Pictures")[0]))
        except OSError:
            pass
    return Path.home() / "Pictures"


def _is_network(path: Path) -> bool:
    text = str(path)
    if text.startswith(("\\\\", "//")):
        return True
    if os.name == "nt" and path.drive:
        import ctypes

        return ctypes.windll.kernel32.GetDriveTypeW(path.drive + "\\") == 4    # DRIVE_REMOTE
    return False


def _is_cloud(path: Path) -> bool:
    return any(part.lower() in _CLOUD or part.lower().startswith("onedrive -") for part in path.parts)


def local_data() -> Path:
    """Where the catalog goes when it cannot sit beside the photographs."""
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Photool"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Photool"
    return Path.home() / ".local" / "share" / "Photool"


def folders_in(path: Path) -> list[dict]:
    out = []
    with os.scandir(path) as entries:
        for entry in entries:
            try:
                if not entry.is_dir() or entry.name.startswith((".", "$")):
                    continue
                if os.name == "nt" and entry.stat(follow_symlinks=False).st_file_attributes & 0x6:
                    continue                             # hidden or system
            except OSError:
                continue
            out.append({"name": entry.name, "path": Path(entry.path).as_posix()})
    return sorted(out, key=lambda f: f["name"].lower())


def _count_photos(path: Path, extensions: list[str]) -> tuple[int, bool]:
    """How many photographs are under ``path``, and whether that is all of them
    (a large library is not walked to its end)."""
    wanted = tuple(e.lower() for e in extensions)
    end = time.monotonic() + COUNT_SECONDS
    found = 0
    for _folder, inside, files in os.walk(path):
        inside[:] = [d for d in inside if not d.startswith((".", "$"))]
        found += sum(1 for f in files if f.lower().endswith(wanted))
        if time.monotonic() > end:
            return found, False
    return found, True


def _can_write(path: Path) -> bool:
    """By writing. Not with tempfile: on Windows it takes a refusal for a name
    already in use, and tries name after name for ever."""
    trial = path / f".photool-{secrets.token_hex(8)}.tmp"
    try:
        with open(trial, "xb"):
            pass
        trial.unlink()
        return True
    except OSError:
        return False


def check_folder(text: str, extensions: Optional[list[str]] = None) -> dict:
    """Whether a folder can be the library, and what is worth saying about it."""
    text = (text or "").strip().strip('"')
    if not text:
        return {"ok": False, "problem": "Choose a folder first."}
    path = Path(text).expanduser()
    if not path.is_absolute():
        return {"ok": False, "problem": "Give the whole path, such as D:/Photos."}
    if path.suffix.lower() == ".photoslibrary":
        return {"ok": False, "problem": "That is the Photos app's own library. Choose an ordinary folder of files."}
    if not path.is_dir():
        return {"ok": False, "problem": "There is no such folder. Is the drive plugged in?", "missing": True}
    windows = Path(os.environ.get("SystemRoot", "C:/Windows")) if os.name == "nt" else None
    if windows and (path == Path(windows.anchor) or path == windows or windows in path.parents):
        return {"ok": False, "problem": "That is where Windows itself lives. Choose the folder that holds your photos."}
    if os.name != "nt" and path == Path("/"):
        return {"ok": False, "problem": "That is the whole computer. Choose the folder that holds your photos."}
    if path == BACKEND.parent or BACKEND.parent in path.parents:
        return {"ok": False, "problem": "That is Photool's own folder. Choose the folder that holds your photos."}
    if not _can_write(path):
        return {"ok": False, "problem": "Photool cannot save anything in that folder (it is read-only, or needs "
                                        "an administrator). It keeps your ratings beside the photos."}
    own = path / ".photomanager"
    existing = (own / "catalog.db").is_file()
    cloud, network = _is_cloud(path), _is_network(path)
    catalog = local_data() if (cloud or network) and not existing else own
    photos, all_counted = _count_photos(path, extensions or Config().import_extensions)
    free = shutil.disk_usage(catalog if catalog.exists() else
                             (path if catalog == own else Path.home())).free
    notes = []
    if existing:
        notes.append("Photool has been used on this folder before. Its ratings and edits are kept.")
    if cloud:
        notes.append("This folder is synced to the cloud. Set it to stay on this computer (in OneDrive: right-click, "
                     "Always keep on this device), or photos have to download before they show.")
    if network:
        notes.append("This folder is on the network. It works, more slowly than a drive in this computer.")
    if free < 10e9:
        notes.append(f"Only {free / 1e9:.0f} GB is free for thumbnails. Allow about 0.6 GB for every 1,000 photos.")
    return {"ok": True, "path": path.as_posix(), "photos": photos, "all_counted": all_counted,
            "free_gb": round(free / 1e9), "catalog": catalog.as_posix(), "catalog_moved": catalog != own,
            "notes": notes}


# ── The optional models ──────────────────────────────────────────────

# ArcFace is taken out of a release pack: what is downloaded is the whole pack.
_PACKED = {"w600k_r50.onnx": 288_621_354, "w600k_mbf.onnx": 14_969_382}


def packs(commercial: bool) -> list[dict]:
    """The models that can be fetched now, as things a person recognises. Paid
    work leaves out every model released for non-commercial use only."""
    from adjust import edges, noise, objects, parts, segment
    from analysis import clip
    from faces import models as faces

    face = faces.RECOGNIZER_MODEL if commercial else faces.ARCFACE_MODEL
    listed = [
        ("faces", "People", "Groups your photos by person. Photool looks for faces in the background, on this computer.",
         [faces.MODELS[faces.DETECTOR_MODEL], faces.MODELS[face]]),
        ("search", "Search by description", "Type \u201ckids at the beach\u201d and get those photos.",
         list(clip.MODELS.values())),
        ("noise", "Noise reduction", "Cleans up grainy photos taken in low light.", [noise.MODEL]),
        ("masks", "Subject, sky and people masks", "Select the sky or the people in one click, and edit only that.",
         [*segment.MODELS.values(), *edges.MODELS.values()]),
        ("objects", "Object masks", "Click any object to select it.",
         list(objects.MODELS[objects.DEFAULT_MODEL]["files"])),
        ("parts", "Hair, skin, eyes and clothes", "Edit one part of a person, or soften skin.",
         list(parts.MODELS.values())),
    ]
    out = []
    for pid, label, what, files in listed:
        limited = [f for f in files if f.noncommercial]
        if commercial:
            files = [f for f in files if not f.noncommercial]
            if pid == "masks":
                label, what = "Subject masks", "Select the main subject in one click, and edit only that."
        if files:
            out.append({"id": pid, "label": label, "what": what, "files": files,
                        "noncommercial": bool(limited) and not commercial,
                        "bytes": sum(_PACKED.get(f.name, f.size) for f in files)})
    return out


class Fetcher:
    """Downloads the chosen models one after another, with progress to show."""

    class Stopped(Exception):
        pass

    def __init__(self, models_dir: str):
        self.models_dir = Path(models_dir)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state = {"status": "idle", "done": 0, "total": 0, "label": "", "failed": []}

    def start(self, chosen: list[dict]) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self.state = {"status": "running", "done": 0, "total": sum(p["bytes"] for p in chosen),
                      "label": "", "failed": []}
        self._thread = threading.Thread(target=self._work, args=(chosen,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _on_bytes(self, n: int) -> None:
        if self._stop.is_set():
            raise Fetcher.Stopped()
        self.state["done"] += n

    def _work(self, chosen: list[dict]) -> None:
        from faces import models

        models.on_bytes = self._on_bytes
        try:
            before = 0
            for pack in chosen:
                self.state["label"] = pack["label"]
                try:
                    for spec in pack["files"]:
                        target = self.models_dir / spec.name
                        if not models.verify(target, spec):
                            models._download(spec, target)
                except models.ModelsUnavailable as exc:
                    self.state["failed"].append({"label": pack["label"], "error": str(exc)})
                before += pack["bytes"]
                self.state["done"] = before      # what was here already, or failed
            self.state["status"] = "done"
        except Fetcher.Stopped:
            for left in self.models_dir.rglob("*.part"):
                left.unlink(missing_ok=True)
            self.state["status"] = "stopped"
        except Exception as exc:                 # the page must not wait for ever
            self.state["failed"].append({"label": self.state["label"], "error": str(exc)})
            self.state["status"] = "done"
        finally:
            models.on_bytes = None


# ── The page's server ────────────────────────────────────────────────

def make_app(port: int, again: bool = False, running: bool = False, config_path: Path = CONFIG,
             on_finish=lambda: None):
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse
    from pydantic import BaseModel

    import exiftool_path
    import login_item
    from serve import _addresses

    config = load_config(str(config_path)) if config_path.is_file() else Config()
    fetcher = Fetcher(config.models_dir)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.fetcher = fetcher
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    @app.middleware("http")
    async def only_this_page(request: Request, call_next):
        if request.headers.get("host", "").lower() not in hosts:
            return JSONResponse({"detail": "Open this page on the computer itself."}, status_code=403)
        if request.url.path.startswith("/setup/") and request.url.path != "/setup/ping" \
                and request.headers.get(HEADER) != "1":
            return JSONResponse({"detail": "Not from the setup page."}, status_code=403)
        return await call_next(request)

    def refuse(message: str, code: int = 400):
        return JSONResponse({"detail": message}, status_code=code)

    @app.get("/")
    def page():
        return HTMLResponse(PAGE.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})

    @app.get("/setup/ping")
    def ping():
        return {"photool_setup": True}

    @app.get("/setup/state")
    def state():
        pictures = pictures_folder()
        return {
            "again": again, "running": running, "port": port, "app_port": config.port if running else port,
            "windows": os.name == "nt", "mac": sys.platform == "darwin",
            "library_root": config.library_root, "folder_pattern": config.folder_pattern,
            "lan_access": config.lan_access, "noncommercial": config.noncommercial_models,
            "starts_at_login": login_item.is_installed(),
            "pictures": pictures.as_posix() if pictures.is_dir() else Path.home().as_posix(),
            "drives": drives(), "addresses": _addresses(), "exiftool": exiftool_path.available(),
        }

    @app.get("/setup/folders")
    def folders(path: str = ""):
        if not path:
            return {"path": "", "parent": None, "folders": [{"name": d, "path": d} for d in drives()]}
        here = Path(path)
        try:
            inside = folders_in(here)
        except OSError:
            return refuse("That folder cannot be opened.")
        top = here.parent == here
        return {"path": here.as_posix(), "parent": "" if top else here.parent.as_posix(), "folders": inside}

    @app.get("/setup/check")
    def check(path: str = ""):
        return check_folder(path, config.import_extensions)

    class NewFolder(BaseModel):
        path: str
        name: str

    @app.post("/setup/folder")
    def make_folder(req: NewFolder):
        name = req.name.strip()
        if not name or name in (".", "..") or re.search(r'[<>:"/\\|?*]', name):
            return refuse('A folder name cannot be empty or contain < > : " / \\ | ? *')
        try:
            (Path(req.path) / name).mkdir()
        except FileExistsError:
            pass
        except OSError:
            return refuse("The folder could not be made there.")
        return {"path": (Path(req.path) / name).as_posix()}

    @app.get("/setup/models")
    def list_models(commercial: bool = False):
        from faces.models import verify

        folder = Path(config.models_dir)
        return {"packs": [{"id": p["id"], "label": p["label"], "what": p["what"],
                           "noncommercial": p["noncommercial"], "mb": max(1, round(p["bytes"] / 1e6)),
                           "here": all(verify(folder / f.name, f) for f in p["files"])}
                          for p in packs(commercial)]}

    class Chosen(BaseModel):
        packs: list[str]
        commercial: bool = False

    @app.post("/setup/models/fetch")
    def fetch(req: Chosen):
        fetcher.start([p for p in packs(req.commercial) if p["id"] in req.packs])
        return fetcher.state

    @app.get("/setup/models/progress")
    def progress():
        return fetcher.state

    @app.post("/setup/models/stop")
    def stop():
        fetcher.stop()
        return fetcher.state

    class Answers(BaseModel):
        library_root: str
        folder_pattern: str = "{year}/{year}-{month}-{day}"
        commercial: bool = False
        lan_access: bool = False
        start_at_login: bool = False

    @app.post("/setup/finish")
    def finish(req: Answers):
        found = check_folder(req.library_root, config.import_extensions)
        if not found["ok"]:
            return refuse(found["problem"])
        values = {"library_root": found["path"], "folder_pattern": req.folder_pattern,
                  "lan_access": req.lan_access, "noncommercial_models": not req.commercial}
        if req.commercial:
            values["face_model"] = "sface"
        elif not config.noncommercial_models and config.face_model == "sface":
            values["face_model"] = "arcface"
        written = load_raw(config_path)
        if found["catalog_moved"] and not written.get("db_path"):
            values["db_path"] = f"{found['catalog']}/catalog.db"
            values["thumbnail_cache"] = f"{found['catalog']}/thumbnails"
        if not running and port != config.port:
            values["port"] = port                # the usual one is taken by something else
        try:
            write_config(values, config_path)
        except OSError as exc:
            return refuse(f"The settings could not be saved: {exc}", 500)
        warning = ""
        if req.start_at_login != login_item.is_installed():
            try:
                failed = login_item.main(["install" if req.start_at_login else "remove"])
            except OSError:
                failed = 1
            if failed:
                warning = "Starting by itself could not be set up. Photool works without it; startup.bat tries again."
        fetcher.stop()
        on_finish()
        return {"ok": True, "restart_needed": running, "warning": warning}

    return app


def load_raw(path: Path) -> dict:
    """What a config file itself says, without the defaults."""
    import yaml

    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}


# ── Starting it ──────────────────────────────────────────────────────

def _asks(url: str) -> Optional[dict]:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=2) as answer:
            data = json.loads(answer.read(10_000))
            return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def is_photool(port: int) -> bool:
    """Whether what answers on this port is Photool, not some other program."""
    return "lan_access" in (_asks(f"http://127.0.0.1:{port}/api/auth/status") or {})


def is_first_run_page(port: int) -> bool:
    return bool((_asks(f"http://127.0.0.1:{port}/setup/ping") or {}).get("photool_setup"))


def choose_port(first: int) -> tuple[int, bool]:
    """A free port from ``first`` on, and whether a setup page is open there already."""
    from serve import already_running

    for port in range(first, first + 20):
        if not already_running(port):
            return port, False
        if is_first_run_page(port):
            return port, True
    raise OSError(f"no free port from {first} to {first + 19}")


def main(argv=None) -> int:
    import uvicorn

    argv = sys.argv[1:] if argv is None else argv
    os.chdir(BACKEND)
    again = "--again" in argv
    config = load_config()
    running = again and is_photool(config.port)
    port, open_already = choose_port(config.port)
    url = f"http://localhost:{port}/"
    if open_already:
        webbrowser.open(url)
        return ELSEWHERE

    ended = {"code": FAILED}
    server: uvicorn.Server

    def on_finish():
        ended["code"] = RUNNING if running else DONE
        # After the answer has gone out.
        threading.Timer(0.5, lambda: setattr(server, "should_exit", True)).start()

    app = make_app(port, again=again, running=running, on_finish=on_finish)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None,
                                           access_log=False, timeout_graceful_shutdown=2))
    print(f"Answer a few questions in the browser to set up Photool: {url}")
    if "--no-browser" not in argv:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    server.run()
    return ended["code"]


if __name__ == "__main__":
    sys.exit(main())
