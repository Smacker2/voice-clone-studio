"""Online updater for Phantom Voices.

Checks a public GitHub raw manifest, downloads changed files over HTTPS,
verifies sha256, backs up replaced files, and rolls back on failure.

The production host is raw.githubusercontent.com. A base-URL override is
honoured only when the UPDATE_BASE_URL environment variable is set (tests).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

APP_NAME = "Phantom Voices"
CONFIG_NAME = "update_config.json"
VERSION_NAME = "version.txt"
SETTINGS_NAME = "update-settings.json"
LAST_UPDATE_NAME = "update-last.json"
TOKEN_NAME = "shutdown-token.txt"
BACKUP_DIRNAME = "updates-backup"

# Production download host. Any other host is refused unless UPDATE_BASE_URL is set.
PRODUCTION_HOST = "raw.githubusercontent.com"
PLACEHOLDER_OWNERS = {"", "YOUR_GITHUB_USER", "YOUR_GITHUB_OWNER", "CHANGEME"}

ALLOWED_EXTS = {
    ".py", ".js", ".css", ".html", ".png", ".ico", ".txt", ".md",
    ".bat", ".sh", ".vbs", ".json", ".spec", ".iss",
}
# Never write into these top-level directories, even if a manifest lists them.
PROTECTED_TOP = {"venv", "data", "models", "updates-backup", ".git", "build", "dist"}
PROTECTED_FILES = {CONFIG_NAME}  # never overwrite the repo location setting
# Directories / files skipped when building a release manifest.
SKIP_DIR_NAMES = PROTECTED_TOP | {
    "__pycache__", ".github", "screenshots", "build-cache", "installer-out",
    "tests", ".venv",
}
SKIP_FILE_NAMES = {CONFIG_NAME, "PATCH_README.txt", ".DS_Store"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".zip", ".log"}

MAX_FILE_BYTES = 32 * 1024 * 1024
USER_AGENT = "PhantomVoices-Updater"

# Data folder name stays VoiceCloneStudio so existing catalogs keep working.
LEGACY_APPDATA_DIR = "VoiceCloneStudio"


class UpdateError(Exception):
    """User-facing update failure (hash mismatch, bad path, apply error, ...)."""


class StaleServerError(Exception):
    """A different version of the app is already bound to the local port."""


# --------------------------------------------------------------------------- paths

def app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def data_dir(root: Path | None = None) -> Path:
    """User data directory. Keeps the historical VoiceCloneStudio / data locations."""
    if os.environ.get("VCS_DATA"):
        return Path(os.environ["VCS_DATA"])
    if getattr(sys, "frozen", False):
        return Path(os.environ.get("APPDATA") or Path.home()) / LEGACY_APPDATA_DIR
    return (root or app_root()) / "data"


def read_version(root: Path | None = None) -> str:
    path = (root or app_root()) / VERSION_NAME
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return "0.0.0"


def parse_version(s: str) -> tuple[int, ...]:
    s = (s or "").strip()
    if not s or not re.match(r"^\d+(\.\d+)*$", s):
        raise UpdateError(f"Invalid version string: {s!r}")
    return tuple(int(p) for p in s.split("."))


def version_gt(a: str, b: str) -> bool:
    """True if version a is strictly newer than b."""
    pa, pb = parse_version(a), parse_version(b)
    n = max(len(pa), len(pb))
    pa += (0,) * (n - len(pa))
    pb += (0,) * (n - len(pb))
    return pa > pb


# --------------------------------------------------------------------------- config / settings

def load_config(root: Path | None = None) -> dict:
    path = (root or app_root()) / CONFIG_NAME
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    if not isinstance(cfg, dict):
        cfg = {}
    return {
        "owner": str(cfg.get("owner") or "").strip(),
        "repo": str(cfg.get("repo") or "").strip(),
        "branch": str(cfg.get("branch") or "main").strip() or "main",
    }


def is_configured(root: Path | None = None) -> bool:
    if (os.environ.get("UPDATE_BASE_URL") or "").strip():
        return True
    cfg = load_config(root)
    if cfg["owner"].upper() in PLACEHOLDER_OWNERS or not cfg["repo"]:
        return False
    return True


def read_settings(d: Path | None = None) -> dict:
    path = (d or data_dir()) / SETTINGS_NAME
    auto = True  # Austin wants auto-install; default ON
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "auto_install" in obj:
            auto = bool(obj["auto_install"])
    except (OSError, ValueError):
        pass
    return {"auto_install": auto}


def write_settings(d: Path, auto_install: bool) -> None:
    d.mkdir(parents=True, exist_ok=True)
    path = d / SETTINGS_NAME
    path.write_text(json.dumps({"auto_install": bool(auto_install)}, indent=2) + "\n", encoding="utf-8")


def read_last_update(d: Path | None = None) -> dict | None:
    path = (d or data_dir()) / LAST_UPDATE_NAME
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def write_last_update(d: Path, payload: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / LAST_UPDATE_NAME).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def clear_last_update(d: Path) -> None:
    try:
        (d / LAST_UPDATE_NAME).unlink(missing_ok=True)
    except OSError:
        pass


# --------------------------------------------------------------------------- shutdown token / stale server

def write_shutdown_token(d: Path) -> str:
    import secrets
    d.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    path = d / TOKEN_NAME
    path.write_text(token, encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return token


def read_shutdown_token(d: Path | None = None) -> str | None:
    path = (d or data_dir()) / TOKEN_NAME
    try:
        tok = path.read_text(encoding="utf-8").strip()
        return tok or None
    except OSError:
        return None


def remote_version(url: str, timeout: float = 2.0) -> str | None:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/version", timeout=timeout) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        ver = str(obj.get("version") or "").strip()
        return ver or None
    except Exception:  # noqa: BLE001
        return None


def request_shutdown(url: str, token: str | None, timeout: float = 3.0) -> bool:
    if not token:
        return False
    endpoint = url.rstrip("/") + "/api/shutdown"
    req = urllib.request.Request(
        endpoint,
        data=b"{}",
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Shutdown-Token": token,
            "User-Agent": USER_AGENT,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:  # noqa: BLE001
        return False


def resolve_existing_server(url: str, local_version: str, d: Path, host: str, port: int,
                            wait_s: float = 5.0) -> str:
    """What to do when host:port is already taken.

    Returns 'reuse' if the running instance is the same version, or 'cleared'
    if we shut it down. Raises StaleServerError if we must not attach to it.
    """
    remote = remote_version(url)
    if remote is not None:
        try:
            same = parse_version(remote) == parse_version(local_version)
        except UpdateError:
            same = remote == local_version
        if same:
            return "reuse"
    token = read_shutdown_token(d)
    if request_shutdown(url, token):
        deadline = time.time() + wait_s
        while time.time() < deadline:
            if not _port_in_use(host, port):
                return "cleared"
            time.sleep(0.1)
    other = remote or "unknown"
    raise StaleServerError(
        f"{APP_NAME} is already running at {url} (version {other}), but this launch is "
        f"version {local_version}. Close the existing window and try again."
    )


def _port_in_use(host: str, port: int) -> bool:
    import socket
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


# --------------------------------------------------------------------------- URL / path safety

def update_base_url(root: Path | None = None) -> str | None:
    override = (os.environ.get("UPDATE_BASE_URL") or "").strip().rstrip("/")
    if override:
        return override
    if not is_configured(root):
        return None
    cfg = load_config(root)
    return (
        f"https://{PRODUCTION_HOST}/{cfg['owner']}/{cfg['repo']}/{cfg['branch']}"
    )


def _allowed_hosts_and_https(base: str) -> tuple[set[str], bool]:
    """Hosts permitted for this check, and whether HTTPS is required."""
    override = (os.environ.get("UPDATE_BASE_URL") or "").strip()
    p = urlparse(base)
    host = (p.hostname or "").lower()
    if override:
        require_https = p.scheme == "https"
        return {host} if host else set(), require_https
    return {PRODUCTION_HOST}, True


def assert_allowed_url(url: str, base: str) -> None:
    p = urlparse(url)
    allowed, require_https = _allowed_hosts_and_https(base)
    if p.scheme not in ("https", "http"):
        raise UpdateError(f"Refusing URL scheme {p.scheme!r}.")
    if require_https and p.scheme != "https":
        raise UpdateError("Updates must be downloaded over HTTPS.")
    if p.scheme == "http" and (p.hostname or "").lower() not in {"127.0.0.1", "localhost", "::1"}:
        raise UpdateError("HTTP is only allowed for local testing.")
    host = (p.hostname or "").lower()
    if host not in allowed:
        raise UpdateError(
            f"Refusing download from host {host!r}. "
            f"Updates come only from {', '.join(sorted(allowed))}."
        )


def safe_relpath(rel: str, root: Path) -> Path:
    """Resolve a manifest path inside root, or raise UpdateError (zip-slip / bad ext / protected)."""
    if not isinstance(rel, str) or not rel.strip():
        raise UpdateError("Empty update path.")
    raw = rel.replace("\\", "/").strip()
    if raw.startswith("/") or raw.startswith("~") or (len(raw) > 1 and raw[1] == ":"):
        raise UpdateError(f"Absolute update path is not allowed: {rel}")
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." or p == "..." for p in parts):
        raise UpdateError(f"Path escapes the app folder: {rel}")
    if parts[0] in PROTECTED_TOP:
        raise UpdateError(f"Refusing to update protected path: {rel}")
    posix = "/".join(parts)
    if posix in PROTECTED_FILES or parts[-1] in PROTECTED_FILES:
        raise UpdateError(f"Refusing to update protected file: {rel}")
    suffix = Path(parts[-1]).suffix.lower()
    if suffix not in ALLOWED_EXTS:
        raise UpdateError(f"File type {suffix or '(none)'} is not allowed in updates: {rel}")
    dest = (root / Path(*parts)).resolve()
    try:
        dest.relative_to(root.resolve())
    except ValueError as e:
        raise UpdateError(f"Path escapes the app folder: {rel}") from e
    return dest


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_bytes(url: str, base: str, timeout: float = 60.0) -> bytes:
    assert_allowed_url(url, base)

    class Guard(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            assert_allowed_url(newurl, base)
            return urllib.request.HTTPRedirectHandler.redirect_request(
                self, req, fp, code, msg, headers, newurl
            )

    handlers: list = [Guard()]
    host = (urlparse(url).hostname or "").lower()
    if host in {"127.0.0.1", "localhost", "::1"}:
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with opener.open(req, timeout=timeout) as resp:
            assert_allowed_url(resp.geturl(), base)
            data = resp.read(MAX_FILE_BYTES + 1)
    except UpdateError:
        raise
    except urllib.error.HTTPError as e:
        raise UpdateError(f"Download failed ({e.code}) for {url}") from e
    except urllib.error.URLError as e:
        raise UpdateError(f"Could not reach the update server: {e.reason}") from e
    except OSError as e:
        raise UpdateError(f"Could not reach the update server: {e}") from e
    if len(data) > MAX_FILE_BYTES:
        raise UpdateError("Update file is too large.")
    return data


def file_url(base: str, rel: str) -> str:
    parts = [urllib.parse.quote(p) for p in rel.replace("\\", "/").split("/") if p and p != "."]
    return base.rstrip("/") + "/" + "/".join(parts)


# --------------------------------------------------------------------------- check / apply

def fetch_manifest(root: Path | None = None) -> dict:
    root = root or app_root()
    base = update_base_url(root)
    if not base:
        raise UpdateError("Updates are not configured (no GitHub repo owner/name yet).")
    assert_allowed_url(base + "/manifest.json", base)
    raw = fetch_bytes(base + "/manifest.json", base, timeout=20)
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise UpdateError("The update manifest is not valid JSON.") from e
    if not isinstance(manifest, dict) or not manifest.get("version"):
        raise UpdateError("The update manifest is missing a version.")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise UpdateError("The update manifest is missing a files list.")
    parse_version(str(manifest["version"]))  # validate
    return manifest


def files_to_change(root: Path, manifest: dict) -> list[dict]:
    """Manifest entries whose sha256 does not match the local file (or the file is new)."""
    needed = []
    for entry in manifest.get("files") or []:
        if not isinstance(entry, dict):
            raise UpdateError("Malformed file entry in the manifest.")
        rel = entry.get("path")
        digest = (entry.get("sha256") or "").strip().lower()
        if not rel or not re.fullmatch(r"[0-9a-f]{64}", digest or ""):
            raise UpdateError(f"Manifest entry is missing a path or sha256: {entry!r}")
        dest = safe_relpath(str(rel), root)  # validates even if unchanged
        rel_posix = dest.relative_to(root.resolve()).as_posix()
        if dest.is_file() and sha256_file(dest) == digest:
            continue
        needed.append({"path": rel_posix, "sha256": digest})
    return needed


def check_for_update(root: Path | None = None, *, silent: bool = True) -> dict:
    """Compare the local version to the published manifest.

    When silent=True (launch-time), network / config problems return
    {ok: True, available: None} with no exception — the app starts anyway.
    """
    root = root or app_root()
    current = read_version(root)
    out = {
        "ok": True,
        "configured": is_configured(root),
        "current": current,
        "available": None,
        "manifest": None,
        "files": [],
        "error": None,
        "offline": False,
    }
    if not out["configured"]:
        return out
    try:
        manifest = fetch_manifest(root)
        remote = str(manifest["version"])
        if not version_gt(remote, current):
            return out
        needed = files_to_change(root, manifest)
        out["available"] = {
            "version": remote,
            "notes": str(manifest.get("notes") or "").strip(),
            "files": [e["path"] for e in needed],
        }
        out["manifest"] = manifest
        out["files"] = needed
        return out
    except UpdateError as e:
        if silent:
            # Offline or repo-not-published: do not block or alarm on startup.
            msg = str(e).lower()
            offline = "could not reach" in msg or "timed out" in msg or "download failed" in msg
            return {**out, "ok": True, "error": None, "offline": offline or True}
        out["ok"] = False
        out["error"] = str(e)
        return out
    except Exception as e:  # noqa: BLE001
        if silent:
            return {**out, "ok": True, "error": None, "offline": True}
        out["ok"] = False
        out["error"] = f"{type(e).__name__}: {e}"
        return out


def apply_update(root: Path, manifest: dict | None = None, *,
                 pip_python: str | None = None, data: Path | None = None,
                 restart: bool = False) -> dict:
    """Download, verify, back up, replace. Rolls back if anything fails."""
    root = root.resolve()
    current = read_version(root)
    if manifest is None:
        manifest = fetch_manifest(root)
    remote = str(manifest["version"])
    if not version_gt(remote, current):
        raise UpdateError(f"Version {remote} is not newer than the installed {current}.")
    needed = files_to_change(root, manifest)
    if not needed:
        return {"ok": True, "from": current, "to": remote, "files": [], "pip": None, "rolled_back": False}

    base = update_base_url(root)
    if not base:
        raise UpdateError("Updates are not configured.")

    staging = Path(tempfile.mkdtemp(prefix="pv-update-"))
    backup_root = root / BACKUP_DIRNAME / current
    replaced_rels: list[str] = []
    added_rels: list[str] = []
    req_changed = False
    installed = False
    try:
        for entry in needed:
            rel = entry["path"]
            safe_relpath(rel, root)
            blob = fetch_bytes(file_url(base, rel), base)
            digest = sha256_bytes(blob)
            if digest != entry["sha256"]:
                raise UpdateError(
                    f"Hash mismatch for {rel}: expected {entry['sha256'][:12]}…, got {digest[:12]}…"
                )
            staged = staging / Path(*rel.split("/"))
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(blob)
            if Path(rel).name == "requirements.txt":
                req_changed = True

        if backup_root.exists():
            backup_root = root / BACKUP_DIRNAME / f"{current}-{time.strftime('%Y%m%d%H%M%S')}"
        backup_root.mkdir(parents=True, exist_ok=True)
        for entry in needed:
            rel = entry["path"]
            dest = root / Path(*rel.split("/"))
            staged = staging / Path(*rel.split("/"))
            if dest.exists():
                bdest = backup_root / Path(*rel.split("/"))
                bdest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dest, bdest)
                replaced_rels.append(rel)
            else:
                added_rels.append(rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".pv-new")
            shutil.copy2(staged, tmp)
            os.replace(tmp, dest)
        installed = True

        pip_result = None
        if req_changed:
            pip_result = pip_install_requirements(root, pip_python or sys.executable)
            if pip_result.get("ok") is not True:
                raise UpdateError(
                    "Files were downloaded, but installing the new requirements failed: "
                    + (pip_result.get("error") or "pip failed")
                    + ". The previous files have been restored."
                )

        last = {
            "from": current,
            "to": remote,
            "notes": str(manifest.get("notes") or "").strip(),
            "files": [e["path"] for e in needed],
            "applied_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "pip": None if not req_changed else "ok",
        }
        write_last_update(data or data_dir(root), last)
        if restart:
            schedule_relaunch(root, pip_python or sys.executable)
        return {"ok": True, "from": current, "to": remote, "files": last["files"],
                "notes": last["notes"], "pip": last["pip"], "rolled_back": False}
    except Exception as e:
        rolled = False
        if installed or replaced_rels or added_rels:
            try:
                rollback_from_backup(root, backup_root, replaced_rels, added_rels)
                rolled = True
            except Exception:  # noqa: BLE001
                rolled = False
        msg = str(e) if isinstance(e, UpdateError) else f"{type(e).__name__}: {e}"
        return {"ok": False, "from": current, "to": remote, "files": [x["path"] for x in needed],
                "pip": None, "rolled_back": rolled, "error": msg}
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        for leftover in root.rglob("*.pv-new"):
            try:
                leftover.unlink()
            except OSError:
                pass


def rollback_from_backup(root: Path, backup_root: Path, replaced_rels: list[str], added_rels: list[str]) -> None:
    for rel in replaced_rels:
        src = backup_root / Path(*rel.split("/"))
        dest = root / Path(*rel.split("/"))
        if src.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".pv-bak")
            shutil.copy2(src, tmp)
            os.replace(tmp, dest)
    for rel in added_rels:
        dest = root / Path(*rel.split("/"))
        try:
            dest.unlink(missing_ok=True)
        except OSError:
            pass



def pip_install_requirements(root: Path, python: str) -> dict:
    req = root / "requirements.txt"
    if not req.exists():
        return {"ok": False, "error": "requirements.txt is missing after the update."}
    try:
        r = subprocess.run(
            [python, "-m", "pip", "install", "-r", str(req)],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=600,
        )
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    if r.returncode != 0:
        err = (r.stderr or r.stdout or "pip exited with an error").strip()
        return {"ok": False, "error": err[-2000:], "returncode": r.returncode}
    return {"ok": True}


_RELAUNCH_HELPER = r"""
import os, socket, subprocess, sys, time, traceback
root, port, log = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cmd = sys.argv[4:]
def say(m):
    try:
        with open(log, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + m + "\n")
    except Exception:
        pass
try:
    say("relaunch helper started, waiting for port %d to free up" % port)
    deadline = time.time() + 30
    while time.time() < deadline:
        s = socket.socket()
        s.settimeout(0.5)
        try:
            busy = s.connect_ex(("127.0.0.1", port)) == 0
        finally:
            s.close()
        if not busy:
            break
        time.sleep(0.4)
    time.sleep(0.8)
    kw = dict(cwd=root, close_fds=True)
    if sys.platform.startswith("win"):
        flags = 0
        for n in ("DETACHED_PROCESS", "CREATE_NEW_PROCESS_GROUP"):
            flags |= int(getattr(subprocess, n, 0))
        kw.update(creationflags=flags, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        kw.update(start_new_session=True)
    p = subprocess.Popen(cmd, **kw)
    say("started %r pid=%s" % (cmd, p.pid))
except Exception:
    say("relaunch failed:\n" + traceback.format_exc())
"""


def _windowless_python(python: str) -> str:
    """On Windows prefer pythonw.exe (no console window) next to the given python.exe."""
    if sys.platform.startswith("win"):
        p = Path(python)
        w = p.with_name("pythonw.exe")
        if p.name.lower() == "python.exe" and w.exists():
            return str(w)
    return python


def schedule_relaunch(root: Path, python: str | None = None, delay: float = 1.2, port: int | None = None) -> None:
    """Start a helper that waits for this process to release the port, then starts a fresh launcher.

    Uses Popen instead of os.execv (which does not replace the process on Windows) and logs to
    data/relaunch.log so a failed restart can be diagnosed.
    """
    python = python or sys.executable
    root = Path(root)
    if getattr(sys, "frozen", False):
        target_argv = [sys.executable]
        helper_python = sys.executable
    else:
        target_argv = [_windowless_python(python), str(root / "launcher.py")]
        helper_python = _windowless_python(python)
    if port is None:
        try:
            port = int(os.environ.get("PORT", "7860"))
        except ValueError:
            port = 7860
    data_dir = root / "data"
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
    except Exception:  # noqa: BLE001
        pass
    log = str(data_dir / "relaunch.log")
    env = os.environ.copy()
    env.pop("VCS_BROWSER", None)
    cmd = [helper_python, "-c", _RELAUNCH_HELPER, str(root), str(port), log, *target_argv]
    kwargs: dict = {"cwd": str(root), "env": env, "close_fds": True}
    if sys.platform.startswith("win"):
        flags = 0
        for name in ("DETACHED_PROCESS", "CREATE_NEW_PROCESS_GROUP"):
            flags |= int(getattr(subprocess, name, 0))
        kwargs["creationflags"] = flags
        kwargs["stdin"] = subprocess.DEVNULL
        kwargs["stdout"] = subprocess.DEVNULL
        kwargs["stderr"] = subprocess.DEVNULL
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(cmd, **kwargs)


def request_process_exit(server=None, delay: float = 0.4) -> None:
    """Stop uvicorn if given, then exit this process. Used after a successful apply."""
    def _go():
        time.sleep(delay)
        if server is not None:
            try:
                server.should_exit = True
                if hasattr(server, "force_exit"):
                    server.force_exit = True
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.3)
        os._exit(0)
    threading.Thread(target=_go, daemon=True, name="pv-exit").start()


# --------------------------------------------------------------------------- release helpers (also used by release.py)

def iter_shippable(root: Path):
    root = root.resolve()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_DIR_NAMES or part.endswith(".egg-info") for part in rel.parts):
            continue
        if path.name in SKIP_FILE_NAMES or path.suffix.lower() in SKIP_SUFFIXES:
            continue
        if path.suffix.lower() not in ALLOWED_EXTS:
            continue
        if rel.as_posix() == "manifest.json":
            continue  # the manifest cannot contain its own hash
        # hidden files except .gitignore
        if any(part.startswith(".") and part != ".gitignore" for part in rel.parts):
            continue
        yield path, rel.as_posix()


def build_manifest(root: Path, version: str, notes: str = "") -> dict:
    files = [{"path": rel, "sha256": sha256_file(path)} for path, rel in iter_shippable(root)]
    return {"version": version, "notes": notes, "files": files}


_apply_lock = threading.Lock()
