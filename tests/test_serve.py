"""
Starting the server on its own (backend/serve.py): a stale page is rebuilt, and a
second start while one is running leaves quietly.
"""

import os
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

import serve  # noqa: E402


def _frontend(tmp_path, built_after_source=True):
    front = tmp_path / "frontend"
    (front / "src").mkdir(parents=True)
    (front / "dist").mkdir()
    source = front / "src" / "App.jsx"
    source.write_text("x")
    built = front / "dist" / "index.html"
    built.write_text("<html>")
    now = time.time()
    os.utime(source, (now - 100, now - 100) if built_after_source else (now, now))
    os.utime(built, (now - 50, now - 50))
    return front


def test_a_page_built_after_its_source_is_fresh(tmp_path):
    assert not serve.page_is_stale(_frontend(tmp_path))


def test_a_source_changed_after_the_build_makes_the_page_stale(tmp_path):
    assert serve.page_is_stale(_frontend(tmp_path, built_after_source=False))


def test_no_built_page_is_stale(tmp_path):
    front = _frontend(tmp_path)
    (front / "dist" / "index.html").unlink()
    assert serve.page_is_stale(front)


def test_a_port_in_use_is_seen_as_running():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        assert serve.already_running(port)
    assert not serve.already_running(port)


def test_npm_is_found_as_a_program_windows_can_start(monkeypatch):
    """Node puts an extension-less ``npm`` shell script beside ``npm.cmd``; started
    as a program it fails with WinError 193, so on Windows npm.cmd is the one."""
    found = {"npm": r"C:\Program Files\nodejs\npm", "npm.cmd": r"C:\Program Files\nodejs\npm.cmd"}
    monkeypatch.setattr(serve.shutil, "which", lambda name: found.get(name))
    monkeypatch.setattr(serve.os, "name", "nt")
    assert serve.find_npm().endswith("npm.cmd")
    monkeypatch.setattr(serve.os, "name", "posix")
    assert serve.find_npm().endswith("npm")


def test_the_real_npm_here_can_be_started():
    import subprocess

    npm = serve.find_npm()
    if npm is None:
        import pytest
        pytest.skip("npm is not installed here")
    out = subprocess.run([npm, "--version"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.strip()


def _started_with(monkeypatch, argv=(), running=False, **settings):
    """What uvicorn is asked for, and what the browser is shown, by one start."""
    import uvicorn
    from config import Config

    got = {"opened": []}
    monkeypatch.setattr(serve, "load_config", lambda: Config(library_root="D:/P", port=8123, **settings))
    monkeypatch.setattr(serve, "already_running", lambda port: running)
    monkeypatch.setattr(serve, "page_is_stale", lambda: False)
    monkeypatch.setattr(serve, "FRONTEND", _Built())
    monkeypatch.setattr(serve.os, "chdir", lambda p: None)
    monkeypatch.setattr(serve.webbrowser, "open", got["opened"].append)
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: got.update(options))
    assert serve.main(list(argv)) == 0
    return got


class _Built:
    """A frontend folder whose page is there."""
    def __truediv__(self, name): return self
    def is_file(self): return True


def test_the_network_is_listened_to_only_when_other_devices_may_join(monkeypatch):
    assert _started_with(monkeypatch)["host"] == "127.0.0.1"
    assert _started_with(monkeypatch, lan_access=True)["host"] == "0.0.0.0"


def test_opening_it_twice_shows_the_one_that_is_running(monkeypatch):
    got = _started_with(monkeypatch, argv=["--background", "--open"], running=True)
    assert got == {"opened": ["http://localhost:8123"]}
