"""Logging, crash files and "Report a bug" (Phantom Voices 1.4.3).

* data/logs/app.log: a rotating log (1 MB x 5) with everything the app prints, errors from the server, the helper
  processes (their own logs are attached to reports too) and errors from the page (window.onerror).
* Unhandled exceptions (main thread or any thread) write data/logs/crash-<timestamp>.txt. At the next start the
  page asks "Phantom Voices closed unexpectedly - send a report?".
* Report a bug: a zip in data/reports/ with the description, the last log lines, crash files, versions, GPU info
  and settings. Never voices, audio, Library or model files. User folders and the user name are replaced by
  placeholders. Then the browser opens a prefilled GitHub issue (URL kept under ~7000 characters).
"""
from __future__ import annotations

import io
import json
import logging
import logging.handlers
import os
import platform
import re
import sys
import threading
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

LOG_NAME = "app.log"
LOG_BYTES = 1024 * 1024
LOG_BACKUPS = 5
MAX_URL = 7000
TAIL_LINES = 500
REPO_DEFAULT = ("Smacker2", "voice-clone-studio")
# a report only ever contains these kinds of files (all generated text)
ALLOWED_SUFFIXES = (".txt", ".json", ".log", ".md")
PROCESS_START = time.time()
log = logging.getLogger("pv")
_installed = {"handler": None, "data": None}


def logs_dir(data: Path) -> Path:
    d = Path(data) / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ logging + crash hooks
class _Tee(io.TextIOBase):
    """Copy print() output into the log file, line by line, and still write it to the original stream."""

    def __init__(self, orig, level):
        self.orig, self.level, self.buf = orig, level, ""
        self._lock = threading.Lock()

    def write(self, s):
        if self.orig is not None:
            try:
                self.orig.write(s)
            except Exception:  # noqa: BLE001
                pass
        with self._lock:
            self.buf += str(s)
            while "\n" in self.buf:
                line, self.buf = self.buf.split("\n", 1)
                if line.strip():
                    try:
                        logging.getLogger("pv.out").log(self.level, line.rstrip())
                    except Exception:  # noqa: BLE001
                        pass
        return len(s)

    def flush(self):
        if self.orig is not None:
            try:
                self.orig.flush()
            except Exception:  # noqa: BLE001
                pass

    def isatty(self):
        return False


def setup_logging(data: Path, tee: bool = True) -> Path:
    """Rotating data/logs/app.log for the 'pv' loggers (and print output when tee). Safe to call twice."""
    d = logs_dir(data)
    path = d / LOG_NAME
    if _installed["handler"] is None:
        h = logging.handlers.RotatingFileHandler(path, maxBytes=LOG_BYTES, backupCount=LOG_BACKUPS, encoding="utf-8", delay=True)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root = logging.getLogger()
        root.addHandler(h)
        if root.level > logging.INFO or root.level == logging.NOTSET:
            root.setLevel(logging.INFO)
        for noisy in ("uvicorn.access", "httpx", "urllib3", "numba", "matplotlib"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
        _installed.update(handler=h, data=Path(data))
        if tee and not isinstance(sys.stdout, _Tee):
            sys.stdout = _Tee(sys.stdout, logging.INFO)
            sys.stderr = _Tee(sys.stderr, logging.WARNING)
        log.info("----- Phantom Voices start (pid %s) -----", os.getpid())
    return path


def write_crash(data: Path, exc_type, exc, tb, where: str = "main") -> Path | None:
    try:
        d = logs_dir(data)
        p = d / f"crash-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.txt"
        text = (f"Phantom Voices crash ({where} thread) at {datetime.now().isoformat(timespec='seconds')}\n"
                f"{platform.platform()} / Python {sys.version.split()[0]}\n\n" + "".join(traceback.format_exception(exc_type, exc, tb)))
        with open(p, "a", encoding="utf-8") as f:
            f.write(text)
        log.error("Unhandled exception (%s): %s", where, "".join(traceback.format_exception_only(exc_type, exc)).strip())
        return p
    except Exception:  # noqa: BLE001
        return None


def install_crash_hooks(data: Path) -> None:
    prev = sys.excepthook

    def hook(t, e, tb):
        if not issubclass(t, KeyboardInterrupt):
            write_crash(data, t, e, tb, "main")
        prev(t, e, tb)
    sys.excepthook = hook
    prev_t = threading.excepthook

    def thook(args):
        if args.exc_type is not SystemExit:
            write_crash(data, args.exc_type, args.exc_value, args.exc_traceback, getattr(args.thread, "name", "thread"))
        prev_t(args)
    threading.excepthook = thook


def _seen_path(data: Path) -> Path:
    return logs_dir(data) / "crash-seen.json"


def pending_crashes(data: Path, before: float | None = None) -> list[dict]:
    """Crash files from earlier runs the user hasn't answered yet."""
    before = PROCESS_START if before is None else before
    try:
        seen = float(json.loads(_seen_path(data).read_text()).get("until", 0))
    except (OSError, ValueError, AttributeError):
        seen = 0.0
    out = []
    for p in sorted(logs_dir(data).glob("crash-*.txt")):
        try:
            m = p.stat().st_mtime
        except OSError:
            continue
        if seen < m < before:
            first = ""
            try:
                lines = p.read_text(encoding="utf-8", errors="replace").strip().splitlines()
                first = lines[-1] if lines else ""
            except OSError:
                pass
            out.append({"file": p.name, "at": m, "summary": first[:200]})
    return out


def dismiss_crashes(data: Path) -> None:
    _seen_path(data).write_text(json.dumps({"until": time.time()}), encoding="utf-8")


# ------------------------------------------------------------------ scrubbing
def scrub(text: str, paths: dict | None = None, user: str | None = None) -> str:
    """Replace known folders (longest first) and the user name / user-folder names with placeholders."""
    if not text:
        return text
    s = str(text)
    reps = []
    for label, p in (paths or {}).items():
        if p:
            p = str(p)
            reps += [(p, label), (p.replace("\\", "/"), label), (p.replace("/", "\\"), label)]
    for old, new in sorted(set(reps), key=lambda r: -len(r[0])):
        if len(old) >= 3:
            s = s.replace(old, new)
    s = re.sub(r"(?i)([A-Z]:[\\/]+(?:Users|Documents and Settings)[\\/]+)[^\\/:*?\"<>|\r\n]+", r"\1<USER>", s)
    s = re.sub(r"(/(?:home|Users)/)[^/\s'\"]+", r"\1<USER>", s)
    s = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "<EMAIL>", s)
    user = user if user is not None else (os.environ.get("USERNAME") or os.environ.get("USER") or "")
    if user and len(user) >= 3:
        s = re.sub(rf"(?i)(?<![A-Za-z0-9]){re.escape(user)}(?![A-Za-z0-9])", "<USER>", s)
    return s


def default_paths(data: Path, app_root: Path) -> dict:
    return {"<DATA>": str(Path(data).resolve()), "<APP>": str(Path(app_root).resolve()), "<HOME>": str(Path.home())}


# ------------------------------------------------------------------ report
def tail_lines(path: Path, n: int = TAIL_LINES) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 400_000))
            data = f.read().decode("utf-8", errors="replace")
        return data.splitlines()[-n:]
    except OSError:
        return []


def log_tail(data: Path, n: int = TAIL_LINES) -> list[str]:
    d = logs_dir(data)
    lines: list[str] = []
    for p in sorted(d.glob(LOG_NAME + ".*"), key=lambda q: q.name, reverse=True) + [d / LOG_NAME]:
        lines += tail_lines(p, n)
    return lines[-n:]


def system_info(extra: dict | None = None) -> dict:
    info = {"os": platform.platform(), "machine": platform.machine(), "python": sys.version.split()[0],
            "frozen": bool(getattr(sys, "frozen", False))}
    if sys.platform.startswith("win"):
        try:
            info["windows"] = platform.win32_ver()[:3]
        except Exception:  # noqa: BLE001
            pass
    try:
        from importlib.metadata import version
        for pkg in ("torch", "torchaudio", "coqui-tts", "TTS", "numpy", "fastapi", "pywebview"):
            try:
                info[f"pkg_{pkg}"] = version(pkg)
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    info.update(extra or {})
    return info


def build_report(data: Path, description: str, steps: str = "", *, app_version: str = "", info: dict | None = None,
                 settings: dict | None = None, extra_logs: dict | None = None, paths: dict | None = None,
                 user: str | None = None) -> dict:
    """Write data/reports/report-<ts>.zip. Only generated text goes in (no voices, audio, Library or models)."""
    data = Path(data)
    paths = paths or {}
    rd = data / "reports"
    rd.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = rd / f"report-{stamp}.zip"
    sc = lambda t: scrub(t, paths, user)  # noqa: E731
    sysinfo = system_info(info)
    sysinfo["app_version"] = app_version
    tail = log_tail(data)
    crashes = sorted(logs_dir(data).glob("crash-*.txt"))[-5:]
    members: dict[str, str] = {
        "description.txt": sc(f"What happened:\n{description.strip()}\n\nSteps to reproduce:\n{(steps or '').strip() or '(not given)'}\n"),
        "system.json": sc(json.dumps(sysinfo, indent=2, default=str)),
        "settings.json": sc(json.dumps(settings or {}, indent=2, default=str)),
        "logs/app.log.txt": sc("\n".join(tail)),
    }
    for name, p in (extra_logs or {}).items():
        lines = tail_lines(Path(p), 200)
        if lines:
            members[f"logs/{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}.txt"] = sc("\n".join(lines))
    for p in crashes:
        try:
            members[f"crashes/{p.name}"] = sc(p.read_text(encoding="utf-8", errors="replace")[-200_000:])
        except OSError:
            pass
    tmp = out.with_name(out.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in members.items():
            assert name.endswith(ALLOWED_SUFFIXES), name
            z.writestr(name, text)
    os.replace(tmp, out)
    return {"path": str(out), "name": out.name, "bytes": out.stat().st_size, "files": sorted(members),
            "summary": sysinfo, "log_tail": [sc(x) for x in tail[-60:]], "crashes": [p.name for p in crashes]}


def issue_url(title: str, description: str, steps: str, sysinfo: dict, log_tail_lines: list[str], zip_path: str,
              owner: str | None = None, repo: str | None = None, max_len: int = MAX_URL, paths: dict | None = None,
              user: str | None = None) -> str:
    """A prefilled new-issue link, never longer than max_len characters (the log tail is cut to fit)."""
    owner, repo = owner or REPO_DEFAULT[0], repo or REPO_DEFAULT[1]
    base = f"https://github.com/{quote(owner)}/{quote(repo)}/issues/new?"
    sc = lambda t: scrub(t, paths, user)  # noqa: E731
    keys = ("app_version", "os", "python", "pkg_torch", "gpu", "gpu_driver", "vram_mb", "engine", "device")
    sys_lines = "\n".join(f"- {k}: {sysinfo[k]}" for k in keys if sysinfo.get(k) not in (None, ""))
    zip_note = sc(f"The full report (logs, settings, crash files; no voices or audio) is saved at `{zip_path}`. Drag that zip into this issue to attach it.")
    t = sc((title or "Bug report").strip())[:120]

    def body(log_lines: list[str], desc_max: int) -> str:
        d = sc(description.strip())[:desc_max]
        st = sc((steps or "").strip())[:desc_max]
        parts = ["### What happened", d or "(no description)"]
        if st:
            parts += ["### Steps to reproduce", st]
        parts += ["### System", sys_lines or "-", "### Report file", zip_note]
        if log_lines:
            parts += ["### Last log lines", "```", "\n".join(log_lines), "```"]
        return "\n\n".join(parts)

    def url(b: str) -> str:
        return base + "title=" + quote(t, safe="") + "&body=" + quote(b, safe="")

    lines = [sc(x)[:300] for x in (log_tail_lines or [])][-80:]
    desc_max = 2500
    u = url(body(lines, desc_max))
    while len(u) > max_len and lines:
        lines = lines[max(1, len(lines) // 4):] if len(lines) > 4 else lines[1:]
        u = url(body(lines, desc_max))
    while len(u) > max_len and desc_max > 200:
        desc_max = int(desc_max * 0.7)
        u = url(body([], desc_max))
    if len(u) > max_len:
        u = u[:max_len]
        u = u[: u.rfind("%")] if "%" in u[-3:] else u
    return u
