"""Global hotkey for the live effect (Phantom Voices 1.4.3).

One key combination (default Ctrl+Alt+V) flips the live voice effect between ON (your voice is converted) and
BYPASS (your clean microphone is passed straight through to the monitor and the virtual mic), so you can switch
mid-conversation in Discord without opening the window.

* Windows: RegisterHotKey on a background thread with its own message loop. It works while the app is unfocused
  or minimized, needs no admin rights and no extra packages, and the key is not swallowed from other apps except
  for that exact combination. If another program already owns the combination, registration fails and the
  Settings menu says so.
* Other systems: no global hotkey; the page still reacts to the key while the window is focused.

Settings live in data/hotkey-settings.json: {"binding": "Ctrl+Alt+V", "enabled": true, "beep": true}.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

SETTINGS_NAME = "hotkey-settings.json"
DEFAULT_BINDING = "Ctrl+Alt+V"
DEFAULTS = {"binding": DEFAULT_BINDING, "enabled": True, "beep": True}

MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_WIN, MOD_NOREPEAT = 0x0001, 0x0002, 0x0004, 0x0008, 0x4000
MOD_ORDER = (("Ctrl", MOD_CONTROL), ("Alt", MOD_ALT), ("Shift", MOD_SHIFT), ("Win", MOD_WIN))
MOD_ALIASES = {"ctrl": "Ctrl", "control": "Ctrl", "ctl": "Ctrl", "alt": "Alt", "option": "Alt", "shift": "Shift",
               "win": "Win", "windows": "Win", "super": "Win", "meta": "Win", "cmd": "Win", "os": "Win"}

# key name -> Windows virtual-key code
KEYS: dict[str, int] = {}
for _c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    KEYS[_c] = ord(_c)
for _d in "0123456789":
    KEYS[_d] = ord(_d)
for _i in range(1, 25):
    KEYS[f"F{_i}"] = 0x6F + _i              # F1 = 0x70
for _i in range(10):
    KEYS[f"Num{_i}"] = 0x60 + _i
KEYS.update({"Space": 0x20, "Enter": 0x0D, "Tab": 0x09, "Backspace": 0x08, "Insert": 0x2D, "Delete": 0x2E,
             "Home": 0x24, "End": 0x23, "PageUp": 0x21, "PageDown": 0x22, "Left": 0x25, "Up": 0x26, "Right": 0x27,
             "Down": 0x28, "Pause": 0x13, "ScrollLock": 0x91, "PrintScreen": 0x2C, "NumAdd": 0x6B,
             "NumSubtract": 0x6D, "NumMultiply": 0x6A, "NumDivide": 0x6F, "NumDecimal": 0x6E,
             "Minus": 0xBD, "Equal": 0xBB, "Comma": 0xBC, "Period": 0xBE, "Slash": 0xBF, "Semicolon": 0xBA,
             "Quote": 0xDE, "BracketLeft": 0xDB, "BracketRight": 0xDD, "Backslash": 0xDC, "Backquote": 0xC0})
KEY_ALIASES = {k.lower(): k for k in KEYS}
KEY_ALIASES.update({"esc": None, "escape": None, "return": "Enter", "del": "Delete", "ins": "Insert", "pgup": "PageUp",
                    "pgdn": "PageDown", "pagedn": "PageDown", "spacebar": "Space", "-": "Minus", "=": "Equal",
                    ",": "Comma", ".": "Period", "/": "Slash", ";": "Semicolon", "'": "Quote", "[": "BracketLeft",
                    "]": "BracketRight", "\\": "Backslash", "`": "Backquote", "prtsc": "PrintScreen"})
# keys that are fine on their own (rarely typed); everything else needs Ctrl, Alt or Win
SOLO_OK = {f"F{i}" for i in range(13, 25)} | {"Pause", "ScrollLock"}
# combinations Windows or common apps own; refused with a reason
RESERVED = {"Ctrl+Alt+Delete": "Windows reserves Ctrl+Alt+Delete.", "Alt+F4": "Alt+F4 closes windows.",
            "Alt+Tab": "Alt+Tab switches windows.", "Ctrl+Shift+Escape": "Opens Task Manager.",
            "Win+L": "Windows reserves Win+L (lock).", "Ctrl+C": "Ctrl+C is copy.", "Ctrl+V": "Ctrl+V is paste.",
            "Ctrl+X": "Ctrl+X is cut.", "Ctrl+Z": "Ctrl+Z is undo.", "Ctrl+A": "Ctrl+A is select all."}


class BindingError(ValueError):
    pass


def parse_binding(text: str) -> tuple[str, int, int]:
    """'ctrl + alt + v' -> ('Ctrl+Alt+V', modifiers, vk). Raises BindingError with a message for the user."""
    if not isinstance(text, str) or not text.strip():
        raise BindingError("Press a key combination.")
    raw = [p.strip() for p in text.replace(" ", "").split("+")]
    if text.strip().endswith("++"):          # 'Ctrl++' means Ctrl and the plus key
        raw = raw[:-2] + ["NumAdd"]
    raw = [p for p in raw if p]
    mods: list[str] = []
    key = None
    for p in raw:
        m = MOD_ALIASES.get(p.lower())
        if m:
            if m not in mods:
                mods.append(m)
            continue
        if key is not None:
            raise BindingError("Use one key plus modifiers (Ctrl, Alt, Shift, Win).")
        if p.lower() not in KEY_ALIASES or KEY_ALIASES[p.lower()] is None:
            raise BindingError(f"'{p}' can't be used as a hotkey key.")
        key = KEY_ALIASES[p.lower()]
    if key is None:
        raise BindingError("Add a key to the modifiers (for example Ctrl+Alt+V).")
    mods = [n for n, _ in MOD_ORDER if n in mods]
    if not any(m in mods for m in ("Ctrl", "Alt", "Win")) and key not in SOLO_OK:
        raise BindingError("Use Ctrl, Alt or Win with that key, so normal typing doesn't trigger it.")
    canon = "+".join(mods + [key])
    if canon in RESERVED:
        raise BindingError(RESERVED[canon])
    flags = 0
    for n, f in MOD_ORDER:
        if n in mods:
            flags |= f
    return canon, flags, KEYS[key]


def normalize(text: str) -> str:
    return parse_binding(text)[0]


# ------------------------------------------------------------------ settings
def load_settings(data: Path) -> dict:
    out = dict(DEFAULTS)
    try:
        raw = json.loads((Path(data) / SETTINGS_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = None
    if isinstance(raw, dict):
        b = raw.get("binding")
        if b == "":
            out["binding"] = ""
        elif isinstance(b, str):
            try:
                out["binding"] = normalize(b)
            except BindingError:
                pass
        for k in ("enabled", "beep"):
            if isinstance(raw.get(k), bool):
                out[k] = raw[k]
    return out


def save_settings(data: Path, changes: dict) -> dict:
    cur = load_settings(data)
    if "binding" in changes:
        b = changes["binding"]
        cur["binding"] = "" if b in (None, "") else normalize(b)
    for k in ("enabled", "beep"):
        if isinstance(changes.get(k), bool):
            cur[k] = changes[k]
    p = Path(data) / SETTINGS_NAME
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(cur), encoding="utf-8")
    os.replace(tmp, p)
    return cur


# ------------------------------------------------------------------ the live effect switch
class LiveFx:
    """ON = the voice is converted; OFF (bypass) = the clean mic is passed through. Thread-safe."""

    def __init__(self, beeper=None):
        self._lock = threading.Lock()
        self.enabled = True
        self.changed_at = 0.0
        self.toggles = 0
        self.source = None
        self.beeper = beeper
        self.listeners: list = []

    def set(self, enabled: bool, source: str = "app", beep: bool = False) -> dict:
        with self._lock:
            changed = bool(enabled) != self.enabled
            self.enabled = bool(enabled)
            if changed:
                self.changed_at = time.time()
                self.toggles += 1
                self.source = source
        if changed:
            if beep and self.beeper:
                try:
                    self.beeper(self.enabled)
                except Exception:  # noqa: BLE001
                    pass
            for fn in list(self.listeners):
                try:
                    fn(self.enabled)
                except Exception:  # noqa: BLE001
                    pass
        return self.public()

    def toggle(self, source: str = "app", beep: bool = False) -> dict:
        return self.set(not self.enabled, source, beep)

    @property
    def bypass(self) -> bool:
        return not self.enabled

    def public(self) -> dict:
        return {"enabled": self.enabled, "bypass": not self.enabled, "changed_at": self.changed_at,
                "toggles": self.toggles, "source": self.source}


def default_beeper(on: bool) -> None:
    """A short rising (on) or falling (off) beep on the default sound device. Windows only; elsewhere the page beeps."""
    if not sys.platform.startswith("win"):
        return

    def run():
        try:
            import winsound
            if on:
                winsound.Beep(660, 60); winsound.Beep(990, 70)
            else:
                winsound.Beep(990, 60); winsound.Beep(520, 80)
        except Exception:  # noqa: BLE001
            pass
    threading.Thread(target=run, daemon=True, name="pv-beep").start()


# ------------------------------------------------------------------ global registration
class WinBackend:
    """RegisterHotKey on a dedicated thread (hotkeys belong to the thread that registers them)."""
    WM_HOTKEY, WM_APP_REBIND, WM_QUIT = 0x0312, 0x8001, 0x0012
    HOTKEY_ID = 0xB0A1

    def __init__(self):
        self._thread = None
        self._tid = 0
        self._want = None          # (mods, vk) or None
        self._result = threading.Event()
        self._last = (False, "not started")
        self.on_hotkey = None

    def available(self) -> bool:
        return sys.platform.startswith("win")

    def _loop(self):
        import ctypes
        from ctypes import wintypes
        user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
        self._tid = kernel32.GetCurrentThreadId()
        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)     # create this thread's message queue
        registered = False

        def apply():
            nonlocal registered
            if registered:
                user32.UnregisterHotKey(None, self.HOTKEY_ID)
                registered = False
            if self._want is None:
                self._last = (True, None)
            else:
                mods, vk = self._want
                if user32.RegisterHotKey(None, self.HOTKEY_ID, mods | MOD_NOREPEAT, vk):
                    registered = True
                    self._last = (True, None)
                else:
                    err = kernel32.GetLastError()
                    why = ("Another program already uses this key combination. Pick a different one."
                           if err == 1409 else f"Windows refused the hotkey (error {err}).")
                    self._last = (False, why)
            self._result.set()

        apply()
        while True:
            r = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if r == 0 or r == -1:
                break
            if msg.message == self.WM_HOTKEY and msg.wParam == self.HOTKEY_ID:
                cb = self.on_hotkey
                if cb:
                    try:
                        cb()
                    except Exception as e:  # noqa: BLE001
                        print("hotkey callback failed:", e)
            elif msg.message == self.WM_APP_REBIND:
                apply()
        if registered:
            user32.UnregisterHotKey(None, self.HOTKEY_ID)

    def register(self, mods: int | None, vk: int | None, timeout: float = 3.0) -> tuple[bool, str | None]:
        self._want = None if vk is None else (mods, vk)
        self._result.clear()
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, daemon=True, name="pv-hotkey")
            self._thread.start()
        else:
            import ctypes
            ctypes.windll.user32.PostThreadMessageW(self._tid, self.WM_APP_REBIND, 0, 0)
        if not self._result.wait(timeout):
            return False, "The hotkey thread did not answer."
        return self._last

    def stop(self):
        if self._thread and self._thread.is_alive() and self._tid:
            try:
                import ctypes
                ctypes.windll.user32.PostThreadMessageW(self._tid, self.WM_QUIT, 0, 0)
            except Exception:  # noqa: BLE001
                pass


class HotkeyManager:
    def __init__(self, data: Path, fx: LiveFx, backend=None):
        self.data = Path(data)
        self.fx = fx
        self.backend = backend if backend is not None else WinBackend()
        self.backend.on_hotkey = self._pressed
        self.state = {"registered": False, "error": None, "global": False, "presses": 0, "last_press": 0.0}
        self._lock = threading.Lock()

    def settings(self) -> dict:
        return load_settings(self.data)

    def _pressed(self):
        s = self.settings()
        self.state["presses"] += 1
        self.state["last_press"] = time.time()
        self.fx.toggle(source="hotkey", beep=s["beep"])

    def apply(self) -> dict:
        """(Re)register the saved binding. Never raises."""
        with self._lock:
            s = self.settings()
            avail = False
            try:
                avail = bool(self.backend.available())
            except Exception:  # noqa: BLE001
                avail = False
            self.state["global"] = avail
            if not avail:
                self.state.update(registered=False, error=None)
                return self.public()
            want = None
            if s["enabled"] and s["binding"]:
                try:
                    _, mods, vk = parse_binding(s["binding"])
                    want = (mods, vk)
                except BindingError as e:
                    self.state.update(registered=False, error=str(e))
                    return self.public()
            try:
                ok, err = self.backend.register(*(want if want else (None, None)))
            except Exception as e:  # noqa: BLE001
                ok, err = False, f"{type(e).__name__}: {e}"
            self.state.update(registered=bool(ok and want), error=None if ok else err)
            return self.public()

    def update(self, changes: dict) -> dict:
        """Save new settings and re-register. A binding Windows refuses is reported (and kept, so the user sees it)."""
        save_settings(self.data, changes)
        return self.apply()

    def public(self) -> dict:
        s = self.settings()
        return {**s, **self.state, "default": DEFAULT_BINDING, "fx": self.fx.public(),
                "note": None if self.state["global"] else "Global hotkeys work in the Windows app. Here the key works while the window is focused."}

    def stop(self):
        try:
            self.backend.stop()
        except Exception:  # noqa: BLE001
            pass
