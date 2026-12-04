"""Linux tests for the Phantom Voices updater and stale-server handling."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import updater  # noqa: E402

results: list[tuple[bool, str, str]] = []


def ok(name, cond, detail=""):
    results.append((bool(cond), name, detail))
    print(("OK  " if cond else "FAIL"), name, "-", detail)
    return bool(cond)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(path: Path, text: str | bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")


class RepoHandler(BaseHTTPRequestHandler):
    """Serves a fake GitHub-raw tree. Optional redirect_to on /redirect-me."""

    tree: Path = Path("/tmp")
    redirect_to: str | None = None

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body: bytes, ctype="application/octet-stream"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/redirect-me"):
            loc = self.redirect_to or "https://example.com/evil"
            self.send_response(302)
            self.send_header("Location", loc)
            self.end_headers()
            return
        rel = urllib.request.unquote(self.path.lstrip("/"))
        target = (self.tree / rel).resolve()
        try:
            target.relative_to(self.tree.resolve())
        except ValueError:
            return self._send(404, b"no")
        if not target.is_file():
            return self._send(404, b"missing")
        ctype = "application/json" if target.suffix == ".json" else "application/octet-stream"
        self._send(200, target.read_bytes(), ctype)


def serve_tree(tree: Path, redirect_to: str | None = None):
    handler = type("H", (RepoHandler,), {"tree": tree, "redirect_to": redirect_to})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    port = httpd.server_address[1]
    return httpd, f"http://127.0.0.1:{port}"


class MiniApp:
    def __init__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="pv-app-"))
        write(self.dir / "version.txt", "1.1.0\n")
        write(self.dir / "update_config.json", json.dumps({
            "owner": "Smacker2", "repo": "voice-clone-studio", "branch": "main"
        }))
        write(self.dir / "requirements.txt", "# base\n")
        write(self.dir / "static" / "app.js", "console.log('old');\n")
        write(self.dir / "readme.txt", "hello\n")
        (self.dir / "data").mkdir()
        (self.dir / "venv").mkdir()
        write(self.dir / "venv" / "marker.txt", "do-not-touch\n")
        write(self.dir / "data" / "voices" / "keep.txt", "catalog\n")

    def cleanup(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def make_repo(files: dict, version="1.1.1", notes="Test patch 1.1.1"):
    repo = Path(tempfile.mkdtemp(prefix="pv-repo-"))
    entries = []
    for rel, content in files.items():
        data = content if isinstance(content, bytes) else content.encode("utf-8")
        write(repo / rel, data)
        entries.append({"path": rel, "sha256": sha(data)})
    manifest = {"version": version, "notes": notes, "files": entries}
    write(repo / "manifest.json", json.dumps(manifest, indent=2))
    return repo, manifest


def test_version_helpers():
    ok("version_gt 1.1.1 > 1.1.0", updater.version_gt("1.1.1", "1.1.0"))
    ok("version_gt 1.1.0 not > 1.1.0", not updater.version_gt("1.1.0", "1.1.0"))
    ok("version_gt 1.0.9 not > 1.1.0", not updater.version_gt("1.0.9", "1.1.0"))
    try:
        updater.parse_version("nope")
        ok("parse_version rejects junk", False)
    except updater.UpdateError:
        ok("parse_version rejects junk", True)


def test_path_rules():
    app = MiniApp()
    try:
        updater.safe_relpath("static/app.js", app.dir)
        ok("safe path allowed", True)
        cases = {
            "dot-dot": "../secret.txt",
            "nested escape": "static/../../secret.txt",
            "absolute": "/etc/passwd",
            "data protected": "data/voices/hack.py",
            "venv protected": "venv/evil.py",
            "update_config protected": "update_config.json",
            "bad ext": "static/photo.jpg",
            "windows drive": "C:/Windows/x.py",
            "backslash escape": "..\\secret.txt",
        }
        for name, rel in cases.items():
            try:
                updater.safe_relpath(rel, app.dir)
                ok(f"reject {name}", False, f"accepted {rel}")
            except updater.UpdateError:
                ok(f"reject {name}", True)
    finally:
        app.cleanup()


def test_host_rules():
    # production (no UPDATE_BASE_URL)
    os.environ.pop("UPDATE_BASE_URL", None)
    base = "https://raw.githubusercontent.com/Smacker2/voice-clone-studio/main"
    try:
        updater.assert_allowed_url(base + "/manifest.json", base)
        ok("allow raw.githubusercontent.com", True)
    except updater.UpdateError as e:
        ok("allow raw.githubusercontent.com", False, str(e))
    for url in (
        "https://github.com/Smacker2/voice-clone-studio/manifest.json",
        "http://raw.githubusercontent.com/Smacker2/voice-clone-studio/main/x",
        "https://evil.example/x",
        "file:///tmp/x",
    ):
        try:
            updater.assert_allowed_url(url, base)
            ok(f"refuse {url}", False, "accepted")
        except updater.UpdateError:
            ok(f"refuse {urlparse_host(url)}", True)


def urlparse_host(url):
    from urllib.parse import urlparse
    p = urlparse(url)
    return f"{p.scheme}://{p.hostname}"


def test_happy_path_and_requirements(pip_python: str):
    app = MiniApp()
    new_js = "console.log('new 1.1.1');\n"
    new_req = "# updated requirements\nsix>=1.0\n"
    repo, manifest = make_repo({
        "version.txt": "1.1.1\n",
        "static/app.js": new_js,
        "requirements.txt": new_req,
    }, notes="JS tweak and requirements refresh")
    httpd, base = serve_tree(repo)
    os.environ["UPDATE_BASE_URL"] = base
    try:
        check = updater.check_for_update(app.dir, silent=False)
        ok("check finds 1.1.1", check.get("available") and check["available"]["version"] == "1.1.1",
           str(check.get("available") or check.get("error")))
        files = set(check["available"]["files"])
        ok("check lists js + requirements + version",
           "static/app.js" in files and "requirements.txt" in files, str(files))

        applied = updater.apply_update(app.dir, check["manifest"], pip_python=pip_python,
                                       data=app.dir / "data", restart=False)
        ok("apply ok", applied.get("ok") is True, applied.get("error") or str(applied))
        ok("version bumped", (app.dir / "version.txt").read_text().strip() == "1.1.1")
        ok("js replaced", (app.dir / "static/app.js").read_text() == new_js)
        ok("requirements replaced", (app.dir / "requirements.txt").read_text() == new_req)
        ok("pip ran", applied.get("pip") == "ok", str(applied.get("pip")))
        bak = app.dir / "updates-backup" / "1.1.0" / "static" / "app.js"
        ok("backup of old js", bak.is_file() and "old" in bak.read_text(), str(bak))
        ok("venv untouched", (app.dir / "venv" / "marker.txt").read_text() == "do-not-touch\n")
        ok("voices untouched", (app.dir / "data" / "voices" / "keep.txt").read_text() == "catalog\n")
        ok("update_config untouched", "Smacker2" in (app.dir / "update_config.json").read_text())
        last = updater.read_last_update(app.dir / "data")
        ok("last-update recorded", last and last.get("to") == "1.1.1" and "static/app.js" in last.get("files", []),
           str(last))
    finally:
        httpd.shutdown()
        os.environ.pop("UPDATE_BASE_URL", None)
        shutil.rmtree(repo, ignore_errors=True)
        app.cleanup()


def test_hash_mismatch():
    app = MiniApp()
    repo, manifest = make_repo({"static/app.js": "console.log('new');\n", "version.txt": "1.1.1\n"})
    # corrupt the advertised hash
    for e in manifest["files"]:
        if e["path"] == "static/app.js":
            e["sha256"] = "0" * 64
    write(repo / "manifest.json", json.dumps(manifest))
    httpd, base = serve_tree(repo)
    os.environ["UPDATE_BASE_URL"] = base
    old = (app.dir / "static" / "app.js").read_text()
    try:
        applied = updater.apply_update(app.dir, manifest, pip_python=sys.executable,
                                       data=app.dir / "data", restart=False)
        ok("hash mismatch rejected", applied.get("ok") is False and "Hash mismatch" in (applied.get("error") or ""),
           str(applied.get("error")))
        ok("js unchanged after hash fail", (app.dir / "static/app.js").read_text() == old)
        ok("version unchanged after hash fail", (app.dir / "version.txt").read_text().strip() == "1.1.0")
    finally:
        httpd.shutdown()
        os.environ.pop("UPDATE_BASE_URL", None)
        shutil.rmtree(repo, ignore_errors=True)
        app.cleanup()


def test_path_traversal_in_manifest():
    app = MiniApp()
    # A well-formed hash for a malicious path; apply must refuse before writing.
    payload = b"pwned"
    repo = Path(tempfile.mkdtemp(prefix="pv-trav-"))
    write(repo / "evil.txt", payload)
    manifest = {
        "version": "1.1.1",
        "notes": "nope",
        "files": [{"path": "../evil.txt", "sha256": sha(payload)}],
    }
    # also try a protected path in a second case
    write(repo / "manifest.json", json.dumps(manifest))
    httpd, base = serve_tree(repo)
    os.environ["UPDATE_BASE_URL"] = base
    try:
        try:
            updater.files_to_change(app.dir, manifest)
            ok("traversal in manifest rejected", False, "files_to_change accepted ../")
        except updater.UpdateError:
            ok("traversal in manifest rejected", True)
        # data/ escape
        manifest2 = {"version": "1.1.1", "notes": "", "files": [
            {"path": "data/voices/hack.py", "sha256": sha(b"x" * 16 + b"from nowhere\n")}
        ]}
        try:
            updater.files_to_change(app.dir, manifest2)
            ok("data path in manifest rejected", False)
        except updater.UpdateError:
            ok("data path in manifest rejected", True)
        ok("catalog still in place", (app.dir / "data" / "voices" / "keep.txt").is_file())
    finally:
        httpd.shutdown()
        os.environ.pop("UPDATE_BASE_URL", None)
        shutil.rmtree(repo, ignore_errors=True)
        app.cleanup()


def test_redirect_refused():
    app = MiniApp()
    repo, manifest = make_repo({"version.txt": "1.1.1\n"})
    httpd, base = serve_tree(repo, redirect_to="https://example.com/malware")
    os.environ["UPDATE_BASE_URL"] = base
    try:
        try:
            updater.fetch_bytes(base + "/redirect-me", base)
            ok("cross-host redirect refused", False, "fetch followed it")
        except updater.UpdateError as e:
            ok("cross-host redirect refused", "host" in str(e).lower() or "refus" in str(e).lower(), str(e))
    finally:
        httpd.shutdown()
        os.environ.pop("UPDATE_BASE_URL", None)
        shutil.rmtree(repo, ignore_errors=True)
        app.cleanup()


def test_offline_silent():
    app = MiniApp()
    os.environ["UPDATE_BASE_URL"] = "http://127.0.0.1:1"  # almost certainly closed
    try:
        check = updater.check_for_update(app.dir, silent=True)
        ok("offline silent ok flag", check.get("ok") is True and check.get("available") is None, str(check))
        ok("offline silent no error banner", check.get("error") is None, str(check.get("error")))
    finally:
        os.environ.pop("UPDATE_BASE_URL", None)
        app.cleanup()


def test_rollback_on_pip_failure(pip_python: str):
    app = MiniApp()
    old_js = (app.dir / "static" / "app.js").read_text()
    repo, manifest = make_repo({
        "version.txt": "1.1.1\n",
        "static/app.js": "console.log('should roll back');\n",
        "requirements.txt": "this-package-definitely-does-not-exist-xyz123==9.9.9\n",
    })
    httpd, base = serve_tree(repo)
    os.environ["UPDATE_BASE_URL"] = base
    try:
        applied = updater.apply_update(app.dir, manifest, pip_python=pip_python,
                                       data=app.dir / "data", restart=False)
        ok("pip failure returns not ok", applied.get("ok") is False, str(applied.get("error")))
        ok("rolled_back flag", applied.get("rolled_back") is True, str(applied))
        ok("js restored after pip fail", (app.dir / "static" / "app.js").read_text() == old_js,
           (app.dir / "static" / "app.js").read_text()[:80])
        ok("version restored after pip fail", (app.dir / "version.txt").read_text().strip() == "1.1.0")
    finally:
        httpd.shutdown()
        os.environ.pop("UPDATE_BASE_URL", None)
        shutil.rmtree(repo, ignore_errors=True)
        app.cleanup()


def test_stale_server():
    # Mini HTTP app implementing /api/version and /api/shutdown
    state = {"version": "1.1.0", "alive": True, "shutdown_calls": 0}
    token_dir = Path(tempfile.mkdtemp(prefix="pv-tok-"))
    token = updater.write_shutdown_token(token_dir)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/api/version"):
                body = json.dumps({"version": state["version"]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404); self.end_headers()

        def do_POST(self):
            if self.path.startswith("/api/shutdown"):
                got = self.headers.get("X-Shutdown-Token")
                state["shutdown_calls"] += 1
                if got != token:
                    self.send_response(403); self.end_headers(); return
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                threading.Thread(target=lambda: (time.sleep(0.15), httpd.shutdown()), daemon=True).start()
            else:
                self.send_response(404); self.end_headers()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = httpd.server_address[1]
    url = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        action = updater.resolve_existing_server(url, "1.1.0", token_dir, "127.0.0.1", port)
        ok("same version reuses server", action == "reuse", action)
        ok("reuse did not shutdown", state["shutdown_calls"] == 0, str(state["shutdown_calls"]))

        action = updater.resolve_existing_server(url, "1.1.1", token_dir, "127.0.0.1", port, wait_s=3)
        ok("newer launch shuts down old server", action == "cleared", action)
        time.sleep(0.2)
        in_use = updater._port_in_use("127.0.0.1", port)
        ok("port freed after shutdown", not in_use)
    finally:
        try:
            httpd.shutdown()
        except Exception:
            pass
        shutil.rmtree(token_dir, ignore_errors=True)

    # shutdown refused -> StaleServerError, do not reuse
    state2 = {"version": "1.1.0"}

    class H2(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = json.dumps({"version": "1.1.0"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            self.send_response(403); self.end_headers()

    httpd2 = ThreadingHTTPServer(("127.0.0.1", 0), H2)
    port2 = httpd2.server_address[1]
    url2 = f"http://127.0.0.1:{port2}"
    threading.Thread(target=httpd2.serve_forever, daemon=True).start()
    d2 = Path(tempfile.mkdtemp(prefix="pv-tok2-"))
    updater.write_shutdown_token(d2)
    try:
        try:
            updater.resolve_existing_server(url2, "1.1.1", d2, "127.0.0.1", port2, wait_s=0.5)
            ok("stale without shutdown raises", False, "no error")
        except updater.StaleServerError as e:
            ok("stale without shutdown raises", "already running" in str(e).lower() and "1.1.1" in str(e), str(e))
        ok("stale port still in use (not silently reused)", updater._port_in_use("127.0.0.1", port2))
    finally:
        httpd2.shutdown()
        shutil.rmtree(d2, ignore_errors=True)


def test_real_server_version_and_shutdown():
    """Start the real app server (skip bg updates) and exercise /api/version + /api/shutdown."""
    port = 8765
    # pick a free port
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    data = Path(tempfile.mkdtemp(prefix="pv-srvdata-"))
    env = os.environ.copy()
    env.update({
        "VCS_DATA": str(data),
        "VCS_SKIP_UPDATE": "1",
        "PORT": str(port),
        "HOST": "127.0.0.1",
        "NO_BROWSER": "1",
        "COQUI_TOS_AGREED": "1",
    })
    env.pop("UPDATE_BASE_URL", None)
    proc = subprocess.Popen(
        [str(ROOT / "venv" / "bin" / "python"), str(ROOT / "server.py")],
        cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        ready = False
        for _ in range(80):
            try:
                with urllib.request.urlopen(url + "/api/version", timeout=1) as r:
                    ver = json.loads(r.read())
                ready = True
                break
            except Exception:
                if proc.poll() is not None:
                    out = proc.stdout.read().decode("utf-8", "replace") if proc.stdout else ""
                    ok("real server started", False, f"exited {proc.returncode}: {out[-500:]}")
                    return
                time.sleep(0.15)
        if not ready:
            ok("real server started", False, "timeout")
            return
        ok("real /api/version", ver.get("version") == updater.read_version(ROOT) and ver.get("name") == "Phantom Voices", str(ver))
        token_path = data / "shutdown-token.txt"
        ok("shutdown token written", token_path.is_file())
        token = token_path.read_text().strip()
        # bad token
        req = urllib.request.Request(url + "/api/shutdown", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json", "X-Shutdown-Token": "nope"})
        try:
            urllib.request.urlopen(req, timeout=2)
            ok("bad shutdown token refused", False)
        except urllib.error.HTTPError as e:
            ok("bad shutdown token refused", e.code == 403, str(e.code))
        # good token
        req = urllib.request.Request(url + "/api/shutdown", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json", "X-Shutdown-Token": token})
        with urllib.request.urlopen(req, timeout=2) as r:
            body = json.loads(r.read())
        ok("good shutdown accepted", body.get("ok") is True, str(body))
        # process should exit
        for _ in range(40):
            if proc.poll() is not None:
                break
            time.sleep(0.1)
        ok("server process exited after shutdown", proc.poll() is not None, f"still running pid={proc.pid}")
        ok("port freed after real shutdown", not updater._port_in_use("127.0.0.1", port))
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except Exception:
                proc.kill()
        shutil.rmtree(data, ignore_errors=True)


def main():
    os.environ.pop("UPDATE_BASE_URL", None)
    pip_python = str(ROOT / "venv" / "bin" / "python")
    # dedicated venv so pip install during tests cannot alter the project venv
    tv = Path(tempfile.mkdtemp(prefix="pv-pipvenv-"))
    print("creating throwaway venv for pip tests...")
    subprocess.check_call([sys.executable, "-m", "venv", str(tv)], stdout=subprocess.DEVNULL)
    pip_python = str(tv / "bin" / "python")
    subprocess.check_call([pip_python, "-m", "pip", "install", "-q", "pip"], stdout=subprocess.DEVNULL)
    try:
        test_version_helpers()
        test_path_rules()
        test_host_rules()
        test_happy_path_and_requirements(pip_python)
        test_hash_mismatch()
        test_path_traversal_in_manifest()
        test_redirect_refused()
        test_offline_silent()
        test_rollback_on_pip_failure(pip_python)
        test_stale_server()
        test_real_server_version_and_shutdown()
    finally:
        shutil.rmtree(tv, ignore_errors=True)
        os.environ.pop("UPDATE_BASE_URL", None)

    fails = [r for r in results if not r[0]]
    print("\n===== SUMMARY =====")
    for c, n, d in results:
        print(("OK  " if c else "FAIL"), n, "|", d)
    print(f"{len(results)-len(fails)}/{len(results)} passed, {len(fails)} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
