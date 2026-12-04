"""Desktop window frame (1.4.2): the themed custom title bar and its safe fallbacks.

* Custom frame (default on, Windows desktop window only): a frameless pywebview window; the app draws its own title
  bar, border and window buttons (static/app.js talks to WindowApi below).
* Native frame: used when the setting is off, when pywebview is too old, or when the last frameless start never
  finished loading (a "pending" marker in data/window-settings.json is checked at the next start).
* On Windows 11 the native frame is also coloured with DwmSetWindowAttribute (dark mode, border and caption colours).

Everything here is defensive: it never raises into the launcher, and does nothing off Windows where it can't apply.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

SETTINGS_NAME = "window-settings.json"
DEFAULTS = {"custom_frame": True, "pending": None, "fallback_reason": None, "theme": "phantom"}
# colours match static/style.css (--bg, --acc, --text)
BG_HEX, ACCENT_HEX, TEXT_HEX = "#0e1018", "#7c6cff", "#e8ebf6"

# 1.4.3: built-in themes. The page has the full palettes (static/style.css, html[data-theme=...]); these are the
# native-frame colours (Windows 11 DwmSetWindowAttribute: caption, border, caption text, dark mode).
THEMES = {
    "phantom": {"label": "Phantom (violet)", "caption": "#0e1018", "border": "#7c6cff", "text": "#e8ebf6", "dark": True},
    "neon":    {"label": "Neon night", "caption": "#08060f", "border": "#ff2bd6", "text": "#fbe9ff", "dark": True},
    "amber":   {"label": "Amber terminal", "caption": "#0d0a05", "border": "#ffb000", "text": "#ffd98a", "dark": True},
    "steel":   {"label": "Steel blue", "caption": "#0c121a", "border": "#3d8fe0", "text": "#e3ebf3", "dark": True},
    "forest":  {"label": "Forest", "caption": "#08120d", "border": "#2fd27a", "text": "#e2f5ea", "dark": True},
    "daylight": {"label": "Daylight (light)", "caption": "#f4f6fb", "border": "#5a4bff", "text": "#1b2033", "dark": False},
}
THEME_ORDER = list(THEMES)


def theme_colors(name: str | None) -> dict:
    return THEMES.get(name or "", THEMES["phantom"])
MIN_W, MIN_H = 820, 600

STATE = {"mode": "browser", "note": None}      # set by the launcher: "custom" | "native" | "browser"


def colorref(hex_color: str) -> int:
    """'#rrggbb' -> Windows COLORREF 0x00BBGGRR."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b << 16) | (g << 8) | r


# --------------------------------------------------------------------------- settings
def _path(data: Path) -> Path:
    return Path(data) / SETTINGS_NAME


def load_settings(data: Path) -> dict:
    out = dict(DEFAULTS)
    try:
        raw = json.loads(_path(data).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            if isinstance(raw.get("custom_frame"), bool):
                out["custom_frame"] = raw["custom_frame"]
            if isinstance(raw.get("pending"), (int, float)):
                out["pending"] = float(raw["pending"])
            if isinstance(raw.get("fallback_reason"), str):
                out["fallback_reason"] = raw["fallback_reason"][:300]
            if raw.get("theme") in THEMES:
                out["theme"] = raw["theme"]
    except (OSError, ValueError):
        pass
    return out


def save_settings(data: Path, changes: dict) -> dict:
    cur = load_settings(data)
    for k, v in (changes or {}).items():
        if k == "theme" and v not in THEMES:
            continue
        if k in DEFAULTS:
            cur[k] = v
    try:
        Path(data).mkdir(parents=True, exist_ok=True)
        tmp = _path(data).with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cur), encoding="utf-8")
        os.replace(tmp, _path(data))
    except OSError:
        pass
    return cur


def public(data: Path) -> dict:
    s = load_settings(data)
    return {"custom_frame": s["custom_frame"], "fallback_reason": s["fallback_reason"], "mode": STATE["mode"], "note": STATE["note"],
            "supported": sys.platform.startswith("win"), "theme": s["theme"],
            "themes": [{"id": k, "label": v["label"], "accent": v["border"], "caption": v["caption"], "dark": v["dark"]} for k, v in THEMES.items()]}


def next_theme(cur: str) -> str:
    i = THEME_ORDER.index(cur) if cur in THEME_ORDER else -1
    return THEME_ORDER[(i + 1) % len(THEME_ORDER)]


def random_theme(cur: str, rng=None) -> str:
    import random
    r = rng or random
    return r.choice([t for t in THEME_ORDER if t != cur] or THEME_ORDER)


# --------------------------------------------------------------------------- choosing the frame
def pywebview_version(webview=None) -> tuple:
    v = None
    try:
        v = getattr(webview, "__version__", None)
    except Exception:  # noqa: BLE001
        v = None
    if not v:
        try:
            from importlib.metadata import version
            v = version("pywebview")
        except Exception:  # noqa: BLE001
            v = None
    nums = []
    for p in str(v or "0").split(".")[:3]:
        digits = "".join(ch for ch in p if ch.isdigit())
        nums.append(int(digits or 0))
    return tuple(nums)


def choose_frame(data: Path, platform: str, webview=None) -> tuple[bool, str | None]:
    """(use_custom_frame, why_not). A previous frameless start that never finished loading turns the setting off."""
    s = load_settings(data)
    if s["pending"] is not None and s["custom_frame"]:
        why = "The custom window frame did not finish starting last time, so the standard frame is used. You can turn it back on in Settings."
        save_settings(data, {"custom_frame": False, "pending": None, "fallback_reason": why})
        return False, why
    if not s["custom_frame"]:
        return False, None
    if not str(platform).startswith("win"):
        return False, "The custom window frame is only used on Windows."
    if webview is not None and pywebview_version(webview) < (5, 0, 0):
        return False, "The custom window frame needs a newer pywebview (5 or later)."
    return True, None


def supported_kwargs(fn, wanted: dict) -> dict:
    """Pass only the keyword arguments this pywebview version accepts."""
    import inspect
    try:
        params = inspect.signature(fn).parameters
        if any(p.kind == p.VAR_KEYWORD for p in params.values()):
            return wanted
        return {k: v for k, v in wanted.items() if k in params}
    except Exception:  # noqa: BLE001
        return wanted


def frameless_kwargs() -> dict:
    # easy_drag stays off so dropping audio/video files onto the page still works; the title bar is a drag region
    return {"frameless": True, "easy_drag": False, "shadow": True}


# --------------------------------------------------------------------------- the js_api the title bar calls
class WindowApi:
    """Methods the custom title bar calls through window.pywebview.api. Never raise into the page."""

    def __init__(self):
        self._window = None
        self._maximized = False
        self._lock = threading.Lock()

    def attach(self, window) -> None:
        self._window = window
        try:
            ev = window.events
            ev.maximized += lambda *a: setattr(self, "_maximized", True)
            ev.restored += lambda *a: setattr(self, "_maximized", False)
        except Exception:  # noqa: BLE001
            pass

    def _call(self, name: str, *a):
        w = self._window
        fn = getattr(w, name, None) if w is not None else None
        if fn is None:
            return False
        try:
            fn(*a)
            return True
        except Exception as e:  # noqa: BLE001
            print("window", name, "failed:", e)
            return False

    def minimize(self) -> bool:
        return self._call("minimize")

    def toggle_maximize(self) -> bool:
        """Returns True when the window is maximized afterwards."""
        with self._lock:
            if self._maximized:
                if self._call("restore"):
                    self._maximized = False
            else:
                if self._call("maximize"):
                    self._maximized = True
            return self._maximized

    def is_maximized(self) -> bool:
        return self._maximized

    def close(self) -> bool:
        return self._call("destroy")

    def pick_folder(self) -> str | None:
        """1.4.3: a native folder picker for the sync / archive folder. None when cancelled or unavailable."""
        w = self._window
        if w is None:
            return None
        try:
            import webview
            kind = getattr(getattr(webview, "FileDialog", None), "FOLDER", None) or getattr(webview, "FOLDER_DIALOG", 20)
            res = w.create_file_dialog(kind)
            if res:
                return str(res[0] if isinstance(res, (list, tuple)) else res)
        except Exception as e:  # noqa: BLE001
            print("folder picker failed:", e)
        return None

    def set_geometry(self, x, y, w, h) -> bool:
        """Resize / move from the edge handles (frameless windows have no native resize border)."""
        try:
            w, h = max(MIN_W, int(w)), max(MIN_H, int(h))
            x, y = int(x), int(y)
        except (TypeError, ValueError):
            return False
        ok = self._call("resize", w, h)
        return self._call("move", x, y) and ok


# --------------------------------------------------------------------------- Windows 11 DWM colouring
DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWA_BORDER_COLOR = 34
DWMWA_CAPTION_COLOR = 35
DWMWA_TEXT_COLOR = 36
DWMWCP_ROUND = 2


def apply_dwm(title: str = "Phantom Voices", attempts: int = 40, delay: float = 0.5, dwm=None, find=None, theme: str | None = None) -> list:
    """Colour the native frame (dark mode, caption, text and border colours, round corners). Returns the attributes
    that were accepted. Old Windows versions simply reject the newer attributes. No-op off Windows."""
    if not sys.platform.startswith("win") and dwm is None:
        return []
    done: list[int] = []
    try:
        if dwm is None:
            import ctypes
            from ctypes import wintypes
            user32, dw = ctypes.windll.user32, ctypes.windll.dwmapi

            def find(t):
                return user32.FindWindowW(None, t)

            def dwm(hwnd, attr, value):
                v = ctypes.c_int(value)
                return dw.DwmSetWindowAttribute(wintypes.HWND(hwnd), ctypes.c_uint(attr), ctypes.byref(v), ctypes.sizeof(v))
        hwnd = 0
        for _ in range(max(1, attempts)):
            hwnd = find(title)
            if hwnd:
                break
            time.sleep(delay)
        if not hwnd:
            return done
        tc = theme_colors(theme) if theme else {"caption": BG_HEX, "border": ACCENT_HEX, "text": TEXT_HEX, "dark": True}
        for attr, val in ((DWMWA_USE_IMMERSIVE_DARK_MODE, 1 if tc["dark"] else 0), (DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND),
                          (DWMWA_BORDER_COLOR, colorref(tc["border"])), (DWMWA_CAPTION_COLOR, colorref(tc["caption"])),
                          (DWMWA_TEXT_COLOR, colorref(tc["text"]))):
            try:
                if dwm(hwnd, attr, val) == 0:
                    done.append(attr)
            except Exception:  # noqa: BLE001
                pass
    except Exception as e:  # noqa: BLE001
        print("DWM colouring skipped:", e)
    return done


def apply_dwm_later(title: str = "Phantom Voices", theme: str | None = None, attempts: int = 40) -> None:
    t = threading.Thread(target=apply_dwm, args=(title, attempts), kwargs={"theme": theme}, daemon=True, name="pv-dwm")
    t.start()
