"""
The first run (first_run.py): the config it writes, the folders it accepts, who may
talk to it, and the licence choice reaching the downloads.
"""

import os
import sys
import threading
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

import first_run  # noqa: E402
import login_item  # noqa: E402
from config import Config, load_config  # noqa: E402
from faces import models  # noqa: E402

HEAD = {"X-Photool-Setup": "1"}


@pytest.fixture
def page(tmp_path, monkeypatch):
    """The setup page's server, writing to a config of its own."""
    asked = []
    monkeypatch.setattr(login_item, "is_installed", lambda: False)
    monkeypatch.setattr(login_item, "main", lambda argv: asked.append(argv) or 0)
    config = tmp_path / "config.yaml"
    finished = []

    def make(**options):
        app = first_run.make_app(8123, config_path=config, on_finish=lambda: finished.append(1), **options)
        return TestClient(app, base_url="http://localhost:8123", headers=HEAD)

    make.config, make.finished, make.login = config, finished, asked
    return make


@pytest.fixture
def library(tmp_path):
    folder = tmp_path / "Fotos \u00e9t\u00e9 \u5c0f"
    folder.mkdir()
    (folder / "IMG_0001.CR3").write_bytes(b"x")
    (folder / "notes.txt").write_bytes(b"x")
    return folder


def test_settings_are_changed_and_the_comments_kept():
    text = '# Where\nlibrary_root: "D:/Photos"\n# db_path: "D:/x.db"\nport_like: 1\n'
    out = first_run.set_values(text, {"library_root": "E:/a \\1 b", "db_path": "C:/c.db", "port": 8001})
    assert "# Where" in out and out.count("library_root") == 1
    assert yaml.safe_load(out) == {"library_root": "E:/a \\1 b", "db_path": "C:/c.db", "port_like": 1, "port": 8001}


def test_the_example_config_takes_every_answer(tmp_path):
    path = tmp_path / "config.yaml"
    first_run.write_config({"library_root": "D:/P", "lan_access": True, "noncommercial_models": False,
                            "face_model": "sface", "db_path": "C:/d.db", "port": 8002}, path)
    config = load_config(str(path))
    assert (config.library_root, config.lan_access, config.face_model, config.db_path, config.port) == \
        ("D:/P", True, "sface", "C:/d.db", 8002)
    assert not config.noncommercial_models and ".cr3" in config.import_extensions


def test_finishing_writes_a_config_that_names_the_folder_exactly(page, library):
    client = page()
    answer = client.post("/setup/finish", json={"library_root": str(library), "lan_access": True})
    assert answer.status_code == 200 and not answer.json()["restart_needed"]
    config = load_config(str(page.config))
    assert Path(config.library_root) == library and config.lan_access and config.noncommercial_models
    assert config.port == 8123            # the usual port was not the one it got
    assert page.finished and page.login == []


def test_paid_work_turns_the_non_commercial_models_off(page, library):
    page().post("/setup/finish", json={"library_root": str(library), "commercial": True, "start_at_login": True})
    config = load_config(str(page.config))
    assert config.face_model == "sface" and not config.noncommercial_models
    assert page.login == [["install"]]
    page().post("/setup/finish", json={"library_root": str(library), "commercial": False})
    assert load_config(str(page.config)).face_model == "arcface"


def test_a_folder_that_cannot_be_the_library_is_refused(page, tmp_path):
    client = page()
    for bad in ("", "Photos", str(tmp_path / "gone"), str(first_run.BACKEND)):
        assert client.post("/setup/finish", json={"library_root": bad}).status_code == 400
    assert not page.config.exists() and not page.finished


@pytest.mark.skipif(os.name != "nt", reason="Windows' own folders")
def test_windows_own_drive_is_not_a_library():
    assert not first_run.check_folder(os.environ["SystemRoot"])["ok"]
    assert not first_run.check_folder(Path(os.environ["SystemRoot"]).anchor)["ok"]


@pytest.mark.skipif(os.name != "nt", reason="tempfile's endless retry is Windows'")
def test_a_folder_that_refuses_writing_is_answered_at_once(tmp_path):
    import subprocess

    who = f"{os.environ['USERDOMAIN']}\\{os.environ['USERNAME']}"
    subprocess.run(["icacls", str(tmp_path), "/deny", f"{who}:(WD)"], check=True, capture_output=True)
    try:
        answer = []
        asking = threading.Thread(target=lambda: answer.append(first_run.check_folder(str(tmp_path))), daemon=True)
        asking.start()
        asking.join(10)
        assert answer and "cannot save" in answer[0]["problem"]
    finally:
        subprocess.run(["icacls", str(tmp_path), "/remove:d", who], check=True, capture_output=True)


def test_a_folder_is_looked_through(library):
    found = first_run.check_folder(str(library))
    assert found["ok"] and found["photos"] == 1 and not found["catalog_moved"]
    assert sorted(p.name for p in library.iterdir()) == ["IMG_0001.CR3", "notes.txt"]    # nothing left behind


def test_the_catalog_stays_out_of_a_synced_folder(page, tmp_path, monkeypatch):
    monkeypatch.setattr(first_run, "local_data", lambda: tmp_path / "local")
    synced = tmp_path / "OneDrive" / "Pictures"
    synced.mkdir(parents=True)
    page().post("/setup/finish", json={"library_root": str(synced)})
    assert Path(load_config(str(page.config)).db_path) == tmp_path / "local" / "catalog.db"
    # Used there before: what is there is kept.
    (synced / ".photomanager").mkdir()
    (synced / ".photomanager" / "catalog.db").write_bytes(b"")
    assert not first_run.check_folder(str(synced))["catalog_moved"]


def test_only_this_computers_own_page_is_answered(page):
    client = page()
    assert client.get("/setup/state").status_code == 200
    assert client.get("/setup/state", headers={"Host": "evil.example:8123"}).status_code == 403
    assert client.get("/setup/folders", headers={"X-Photool-Setup": ""}).status_code == 403


def test_paid_work_is_offered_no_non_commercial_model():
    assert all(not f.noncommercial for p in first_run.packs(commercial=True) for f in p["files"])
    free = {p["id"]: p for p in first_run.packs(commercial=False)}
    assert free["faces"]["noncommercial"] and free["parts"]["noncommercial"] and not free["noise"]["noncommercial"]


def test_a_non_commercial_model_is_not_fetched_when_turned_off(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "allow_noncommercial", False)
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: pytest.fail("it went online"))
    with pytest.raises(models.ModelsUnavailable, match="non-commercial"):
        models._download(models.MODELS[models.ARCFACE_MODEL], tmp_path / "x.onnx")


def test_stopping_a_download_leaves_nothing_half_done(tmp_path, monkeypatch):
    started = threading.Event()

    class Endless:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, n):
            started.set()
            return b"x" * 1000

    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: Endless())
    fetcher = first_run.Fetcher(str(tmp_path))
    fetcher.start([{"label": "X", "bytes": 10, "files": [models.MODELS[models.DETECTOR_MODEL]]}])
    assert started.wait(5)
    fetcher.stop()
    assert fetcher.state["status"] == "stopped" and list(tmp_path.iterdir()) == []
    assert models.on_bytes is None


def test_a_config_saved_by_notepad_or_in_an_old_code_page_is_read(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_bytes('library_root: "D:/\u5c0f\u660e"'.encode("utf-8-sig"))
    assert load_config(str(path)).library_root == "D:/\u5c0f\u660e"
    path.write_bytes(b'library_root: "D:/plain"  # caf\xe9')
    assert load_config(str(path)).library_root == "D:/plain"


def test_serve_asks_first_only_when_no_folder_is_set(monkeypatch):
    import serve

    asked = []
    monkeypatch.setattr(serve, "first_run", lambda again=False: asked.append(again) or first_run.ELSEWHERE)
    monkeypatch.setattr(serve, "load_config", lambda: Config())
    monkeypatch.setattr(serve.os, "chdir", lambda p: None)
    assert serve.main([]) == 0 and asked == [False]
    monkeypatch.setattr(serve, "load_config", lambda: Config(library_root="D:/P"))
    assert serve.main(["--setup"]) == 0 and asked == [False, True]
