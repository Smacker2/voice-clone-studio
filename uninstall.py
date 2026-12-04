"""Clean Uninstall (Phantom Voices 1.4.3).

Two paths, both chosen and confirmed by the user in the Settings menu before anything runs:

  remove_all  "Remove everything": uninstall the program AND delete all of its data (voices, trained models,
              Library, downloaded models, the Seed-VC environment, caches, update backups, settings).
  archive     "Archive my voices, then uninstall": every trained voice is exported as a .pvoice file to a folder
              the user picks, each file is re-read and its hashes verified, the user is shown exactly where they
              are, and only then the program is uninstalled. App data is kept unless the user also ticks
              "delete app data" after a verified archive.

How the uninstall runs:
  * Installed with the setup program: write uninstall_mode.json into the install folder ({"remove_data": ...}),
    start unins000.exe (Inno Setup) and exit. installer.iss reads the marker and deletes the data folder only
    when remove_data is true (see README "Clean Uninstall").
  * Folder / zip install (no uninstaller): write a small helper .bat (Windows) or .sh to the temp folder that
    waits for the app to exit, then deletes the install folder (and the data folder for remove_all only).

Safety: every path that would be deleted must be inside the install folder or the data folder, both must look like
Phantom Voices folders, and dangerous folders (drive roots, the home folder, Program Files, Windows, ...) are
refused. dry_run (the default everywhere except the real button on Windows) only returns the plan.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MARKER = "uninstall_mode.json"
MODES = ("remove_all", "archive")
CONFIRM_WORD = "UNINSTALL"
INSTALL_SIGNS = ("server.py", "PhantomVoices.exe", "version.txt", "launcher.py")
DATA_SIGNS = ("voices", "library", "window-settings.json", "models", "engines", "outputs", "tmp")


class UninstallError(Exception):
    pass


def _r(p) -> Path:
    return Path(p).expanduser().resolve()


def dangerous(p: Path) -> str | None:
    """Why a folder must never be deleted wholesale, or None."""
    p = _r(p)
    if p.parent == p or len(p.parts) <= 2:
        return "a drive or top-level folder"
    home = _r(Path.home())
    if p == home or p in home.parents:
        return "your home folder"
    if p.parent == home:
        return "a folder directly in your home folder"
    names = {p.name.lower()}
    for env in ("PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA", "SYSTEMROOT", "WINDIR", "APPDATA", "LOCALAPPDATA",
                "USERPROFILE", "PUBLIC", "TEMP", "TMP", "ONEDRIVE"):
        v = os.environ.get(env)
        if v and _r(v) == p:
            return f"the {env} folder"
    if names & {"desktop", "documents", "downloads", "program files", "program files (x86)", "windows", "system32",
                "users", "roaming", "onedrive", "dropbox", "etc", "usr", "bin", "var", "opt"}:
        return "a system or personal folder"
    return None


def looks_like_install(p: Path) -> bool:
    p = Path(p)
    return p.is_dir() and sum(1 for s in INSTALL_SIGNS if (p / s).exists()) >= 2


def looks_like_data(p: Path) -> bool:
    p = Path(p)
    return p.is_dir() and (p.name in ("data", "VoiceCloneStudio") or sum(1 for s in DATA_SIGNS if (p / s).exists()) >= 2)


def inside(child: Path, root: Path) -> bool:
    c, r = _r(child), _r(root)
    return c == r or r in c.parents


def find_uninstaller(install_dir: Path) -> Path | None:
    cands = sorted(Path(install_dir).glob("unins*.exe"))
    return cands[-1] if cands else None


def plan(mode: str, install_dir: Path, data_dir: Path, *, remove_data: bool | None = None, archive_dir: str | None = None,
         frozen: bool = False) -> dict:
    """What would happen. Raises UninstallError when it is not safe."""
    if mode not in MODES:
        raise UninstallError("Choose Remove everything or Archive my voices, then uninstall.")
    inst, data = _r(install_dir), _r(data_dir)
    if remove_data is None:
        remove_data = mode == "remove_all"
    for what, p, ok in (("install folder", inst, looks_like_install(inst)), ("data folder", data, looks_like_data(data) or not data.exists())):
        why = dangerous(p)
        if why:
            raise UninstallError(f"Refusing to delete the {what} {p}: it is {why}.")
        if not ok:
            raise UninstallError(f"The {what} {p} doesn't look like a Phantom Voices folder, so nothing will be deleted.")
    if archive_dir:
        a = _r(archive_dir)
        if inside(a, inst) or inside(a, data):
            raise UninstallError("The archive folder is inside the app's folders and would be deleted. Pick another folder.")
    unins = find_uninstaller(inst)
    delete: list[str] = []
    keep: list[str] = []
    data_inside = inside(data, inst)
    if unins is not None:
        method = "uninstaller"
        delete.append(str(inst))            # the uninstaller removes {app}; installer.iss removes the data folder
        if remove_data:
            delete.append(str(data))
        else:
            keep.append(str(data))
    else:
        method = "helper"
        if data_inside and not remove_data:
            # folder install with data/ inside: remove everything in the install folder except data/
            try:
                for c in sorted(inst.iterdir()):
                    if _r(c) == data:
                        keep.append(str(c))
                    else:
                        delete.append(str(c))
            except OSError:
                pass
        else:
            delete.append(str(inst))
            if remove_data and not data_inside:
                delete.append(str(data))
            if not remove_data:
                keep.append(str(data))
    for d in delete:
        if not (inside(d, inst) or inside(d, data)):
            raise UninstallError(f"Internal check failed: {d} is outside the app's folders.")
    notes = []
    if not frozen:
        notes.append("Shared caches outside the app (for example the Hugging Face cache in your user folder) are not touched.")
    return {"mode": mode, "remove_data": bool(remove_data), "method": method, "uninstaller": str(unins) if unins else None,
            "install_dir": str(inst), "data_dir": str(data), "delete": delete, "keep": keep,
            "archive_dir": str(_r(archive_dir)) if archive_dir else None, "notes": notes}


def write_marker(p: dict) -> Path:
    """uninstall_mode.json in the install folder, read by the Inno Setup uninstaller ([Code] in installer.iss)."""
    m = Path(p["install_dir"]) / MARKER
    body = {"version": 1, "mode": p["mode"], "remove_data": bool(p["remove_data"]), "data_dir": p["data_dir"],
            "archive_dir": p.get("archive_dir"), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tmp = m.with_name(MARKER + ".tmp")
    tmp.write_text(json.dumps(body, indent=2), encoding="ascii", errors="replace")
    os.replace(tmp, m)
    return m


def read_marker(install_dir: Path) -> dict | None:
    try:
        d = json.loads((Path(install_dir) / MARKER).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def helper_script(p: dict, pid: int, windows: bool) -> str:
    """The fallback deleter for folder installs. Waits for the app (pid) to exit, then deletes p['delete']."""
    targets = p["delete"]
    if windows:
        lines = ["@echo off", "REM Phantom Voices clean uninstall helper (folder install). Deletes only the paths below.",
                 "setlocal", "set /a tries=0", ":wait",
                 f'tasklist /FI "PID eq {int(pid)}" 2>nul | find "{int(pid)}" >nul',
                 "if not errorlevel 1 (", "  set /a tries+=1", "  if %tries% GEQ 120 goto go", "  timeout /t 1 /nobreak >nul", "  goto wait", ")",
                 ":go", "timeout /t 1 /nobreak >nul"]
        for t in targets:
            t = t.replace('"', "")
            lines.append(f'if exist "{t}\\*" (rmdir /s /q "{t}") else (if exist "{t}" del /f /q "{t}")')
        lines.append('if exist "%USERPROFILE%\\Desktop\\Phantom Voices.lnk" del /f /q "%USERPROFILE%\\Desktop\\Phantom Voices.lnk"')
        lines.append('(goto) 2>nul & del "%~f0"')
        return "\r\n".join(lines) + "\r\n"
    q = lambda s: "'" + s.replace("'", "'\\''") + "'"  # noqa: E731
    lines = ["#!/bin/sh", "# Phantom Voices clean uninstall helper (folder install). Deletes only the paths below.",
             f"i=0; while kill -0 {int(pid)} 2>/dev/null && [ $i -lt 120 ]; do sleep 1; i=$((i+1)); done", "sleep 1"]
    for t in targets:
        lines.append(f"rm -rf -- {q(t)}")
    lines.append('rm -f -- "$0"')
    return "\n".join(lines) + "\n"


def archive_voices(voices: list[dict], folder: str, export_fn, validate_fn, trained_only: bool = True) -> dict:
    """Export each (trained) voice to folder with export_fn(vid, out_path) and verify it with validate_fn(path).
    Returns {"folder", "items": [{name, path, bytes, verified, error}], "ok": all verified}."""
    f = Path(os.path.expandvars(os.path.expanduser((folder or "").strip().strip('"'))))
    if not str(folder or "").strip() or not f.is_absolute():
        raise UninstallError("Choose the full path of a folder for the archive.")
    f.mkdir(parents=True, exist_ok=True)
    pick = [v for v in voices if v.get("trained") or not trained_only]
    items = []
    for v in pick:
        it = {"id": v["id"], "name": v.get("name") or v["id"], "path": None, "bytes": 0, "verified": False, "error": None}
        try:
            res = export_fn(v["id"], f)
            it.update(path=res["path"], bytes=res.get("bytes", 0))
            validate_fn(Path(res["path"]))
            it["verified"] = True
        except Exception as e:  # noqa: BLE001
            it["error"] = str(e) or type(e).__name__
        items.append(it)
    return {"folder": str(f.resolve()), "items": items, "count": len(items),
            "ok": all(i["verified"] for i in items), "trained_only": trained_only}


def run(p: dict, *, dry_run: bool = True, pid: int | None = None, platform: str | None = None, popen=None) -> dict:
    """Carry out a plan. dry_run returns what would be launched without touching anything."""
    platform = platform or sys.platform
    windows = platform.startswith("win")
    out = {"plan": p, "dry_run": bool(dry_run), "launched": None, "script": None, "marker": None}
    if p["method"] == "uninstaller":
        out["launched"] = [p["uninstaller"]]
    else:
        out["script"] = helper_script(p, pid or os.getpid(), windows)
    if dry_run:
        return out
    popen = popen or subprocess.Popen
    out["marker"] = str(write_marker(p))
    if p["method"] == "uninstaller":
        kw = {"close_fds": True}
        if windows:
            kw["creationflags"] = 0x00000008 | 0x00000200   # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        popen([p["uninstaller"]], cwd=tempfile.gettempdir(), **kw)
    else:
        suffix = ".bat" if windows else ".sh"
        fd, path = tempfile.mkstemp(prefix="pv-uninstall-", suffix=suffix)
        with os.fdopen(fd, "w", encoding="ascii", errors="replace", newline="") as fh:
            fh.write(out["script"])
        out["helper_path"] = path
        if windows:
            popen(["cmd", "/c", path], cwd=tempfile.gettempdir(), close_fds=True, creationflags=0x00000008 | 0x00000200 | 0x08000000)
        else:
            os.chmod(path, 0o700)
            popen(["/bin/sh", path], cwd=tempfile.gettempdir(), close_fds=True, start_new_session=True)
    return out
