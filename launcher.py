"""Desktop launcher: starts the local server and shows the UI in a native window
(no browser tab, no address bar).

Windows: Microsoft Edge WebView2 (already on Windows 10/11; run.bat can install the
runtime if it is missing). Microphone access for http://127.0.0.1 is auto-granted
when pywebview's WebView2 hook is available; otherwise WebView2 will prompt.
macOS / Linux: Cocoa / GTK / Qt via pywebview, with a browser fallback.

Usage:
    python launcher.py              # desktop window (falls back to the browser)
    python launcher.py --browser    # force the default browser
    python launcher.py --headless   # start the server only (for tests / CI)
"""
from __future__ import annotations

import multiprocessing
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

import updater

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
if not getattr(sys, "frozen", False):
    ROOT = Path(__file__).resolve().parent


def _fix_std_streams():
    """A windowed (no-console) app has no stdout/stderr; send them to a log file."""
    if getattr(sys, "frozen", False) or sys.stdout is None or "pythonw" in Path(sys.executable).name.lower():
        if getattr(sys, "frozen", False):
            base = Path(os.environ.get("APPDATA") or Path.home()) / "VoiceCloneStudio"
        else:
            base = ROOT / "data"
        base.mkdir(parents=True, exist_ok=True)
        log = open(base / "app.log", "a", buffering=1, encoding="utf-8")
        sys.stdout = sys.stderr = log
        print("\n----- launcher start", time.strftime("%Y-%m-%d %H:%M:%S"), "-----")


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def _wait_up(url: str, timeout: float = 90) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(url + "/api/status", timeout=2).read()
            return True
        except Exception:  # noqa: BLE001
            time.sleep(0.3)
    return False


def _storage_dir() -> Path:
    if getattr(sys, "frozen", False):
        base = Path(os.environ.get("APPDATA") or Path.home()) / "VoiceCloneStudio" / "webview"
    else:
        base = ROOT / "data" / "webview"
    base.mkdir(parents=True, exist_ok=True)
    _clear_stale_web_cache(base)
    return base


def _clear_stale_web_cache(base: Path) -> None:
    """1.4.4: after an update, drop the window's HTTP cache so the new UI files load (keeps settings/storage)."""
    try:
        ver = (ROOT / "version.txt").read_text(encoding="utf-8").strip()
    except Exception:
        ver = ""
    marker = base / "ui-version.txt"
    try:
        if marker.exists() and marker.read_text(encoding="utf-8").strip() == ver:
            return
        import shutil
        for sub in ("Cache", "Code Cache", "GPUCache"):
            shutil.rmtree(base / "EBWebView" / "Default" / sub, ignore_errors=True)
        marker.write_text(ver, encoding="utf-8")
    except Exception:
        pass


def start_backend():
    """Start the FastAPI server in a background thread. Returns (server, url)."""
    os.environ["NO_BROWSER"] = "1"
    import server
    url = f"http://{server.HOST}:{server.PORT}"
    if _port_in_use(server.HOST, server.PORT):
        try:
            action = updater.resolve_existing_server(
                url, updater.read_version(ROOT), updater.data_dir(ROOT),
                server.HOST, server.PORT,
            )
        except updater.StaleServerError:
            raise
        if action == "reuse":
            print(f"Using the server that is already running at {url}")
            return None, url
        print("The previous instance was a different version and has been stopped.")
    srv = server.serve(open_browser=False, block=False)
    threading.Thread(target=srv.run, daemon=True, name="vcs-server").start()
    if not _wait_up(url):
        print("Server did not start in time; see data/app.log or the console.")
    else:
        print(f"Phantom Voices on {url}")
    _trim_later()
    return srv, url


def _trim_later(delay: float = 12.0) -> None:
    """Once the window has settled, hand start-up leftovers (import-time allocations, WebView2 / .NET start-up)
    back to the OS: gc + EmptyWorkingSet on Windows, malloc_trim on Linux. Harmless if it fails."""
    def run():
        try:
            import memory_manager
            memory_manager.release_process_memory()
        except Exception:  # noqa: BLE001
            pass
    t = threading.Timer(delay, run)
    t.daemon = True
    t.start()


def stop_backend(srv) -> None:
    if srv is None:
        return
    srv.should_exit = True
    if hasattr(srv, "force_exit"):
        srv.force_exit = True
    import server
    for _ in range(30):
        if not _port_in_use(server.HOST, server.PORT):
            return
        time.sleep(0.1)


def _is_local_uri(uri: str) -> bool:
    u = (uri or "").lower()
    return u.startswith("http://127.0.0.1") or u.startswith("http://localhost") or \
        u.startswith("https://127.0.0.1") or u.startswith("https://localhost")


def _patch_webview2_mic_permission():
    """Auto-allow microphone (and camera) for this app's localhost origin in WebView2.

    pywebview 6.x does not hook PermissionRequested. We wrap on_webview_ready so a
    getUserMedia call in the Live / Record UI is not silently blocked. Other origins
    are left for WebView2's normal prompt.
    """
    try:
        import webview.platforms.edgechromium as edge
        from Microsoft.Web.WebView2.Core import (  # type: ignore
            CoreWebView2PermissionKind,
            CoreWebView2PermissionState,
        )
    except Exception as e:  # noqa: BLE001
        print("WebView2 permission hook not available (mic may show a prompt):", e)
        return False

    orig = edge.EdgeChrome.on_webview_ready

    def on_webview_ready(self, sender, args):
        orig(self, sender, args)
        if not getattr(args, "IsSuccess", True):
            return
        try:
            def on_permission(_s, ev):
                try:
                    uri = str(ev.Uri)
                    kind = ev.PermissionKind
                    allow_kinds = (
                        CoreWebView2PermissionKind.Microphone,
                        CoreWebView2PermissionKind.Camera,
                        CoreWebView2PermissionKind.Autoplay,
                    )
                    if _is_local_uri(uri) and kind in allow_kinds:
                        ev.State = CoreWebView2PermissionState.Allow
                        if hasattr(ev, "Handled"):
                            ev.Handled = True
                        elif hasattr(ev, "set_Handled"):
                            ev.set_Handled(True)
                except Exception as exc:  # noqa: BLE001
                    print("WebView2 permission handler:", exc)
            sender.CoreWebView2.PermissionRequested += on_permission
        except Exception as exc:  # noqa: BLE001
            print("Could not attach WebView2 PermissionRequested:", exc)

    edge.EdgeChrome.on_webview_ready = on_webview_ready
    return True


def _fallback_message(url: str, err: BaseException) -> None:
    text = (
        "Could not open the Phantom Voices desktop window.\n\n"
        f"Reason: {type(err).__name__}: {err}\n\n"
        f"Opening in your default browser instead. The app is still at:\n{url}\n\n"
        "On Windows, install the WebView2 runtime (run.bat can do this) and pywebview "
        "(venv\\Scripts\\python -m pip install pywebview), then try again."
    )
    print("=" * 70)
    print(text)
    print("=" * 70)
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, text, "Phantom Voices", 0x30)
        except Exception:  # noqa: BLE001
            pass


def _tk_running_window(url, on_quit):
    import tkinter as tk
    root = tk.Tk()
    root.title("Phantom Voices")
    root.geometry("420x180")
    tk.Label(root, text="Phantom Voices is running in your browser",
             font=("Segoe UI", 11, "bold")).pack(pady=(18, 4))
    tk.Label(root, text=url).pack()
    tk.Label(root, text="Close this window to stop the server.", fg="#555").pack(pady=(6, 0))
    row = tk.Frame(root); row.pack(pady=14)
    tk.Button(row, text="Open in browser", width=16, command=lambda: webbrowser.open(url)).pack(side="left", padx=6)
    tk.Button(row, text="Quit", width=10, command=lambda: (on_quit(), root.destroy())).pack(side="left", padx=6)
    root.protocol("WM_DELETE_WINDOW", lambda: (on_quit(), root.destroy()))
    root.mainloop()


def _plat() -> str:
    return sys.platform


def open_desktop_window(url: str) -> bool:
    """Open a native window pointed at the local server. Returns False if that is not possible."""
    try:
        import webview
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "pywebview is not installed. Run:  venv\\Scripts\\python -m pip install pywebview"
            if _plat().startswith("win")
            else "pywebview is not installed. Run:  venv/bin/pip install pywebview"
        ) from e

    if _plat().startswith("win"):
        _patch_webview2_mic_permission()

    import windowframe
    data = updater.data_dir(ROOT)
    custom, why_not = windowframe.choose_frame(data, _plat(), webview)
    if why_not:
        print("Window frame:", why_not)
    kw = dict(title="Phantom Voices", url=url, width=1180, height=920,
              min_size=(820, 600), text_select=True, confirm_close=False,
              background_color="#0e1018")
    # easy_drag must stay off so drag-and-drop of audio/video files onto the page still works
    icon = ROOT / "assets" / "icon.ico"
    if not icon.exists():
        icon = ROOT / "static" / "favicon.ico"
    supported = windowframe.supported_kwargs
    start_kw = dict(private_mode=False, storage_path=str(_storage_dir()))
    if _plat().startswith("win"):
        start_kw["gui"] = "edgechromium"
    elif icon.exists():
        start_kw["icon"] = str(icon)

    def run(use_custom: bool) -> bool:
        """Create the window and run the GUI loop. Returns True once the page loaded."""
        loaded = threading.Event()
        k = dict(kw)
        api = None
        if use_custom:
            api = windowframe.WindowApi()
            k.update(windowframe.frameless_kwargs())
            k["js_api"] = api
            k["url"] = url + ("&" if "?" in url else "?") + "shell=custom"
            windowframe.save_settings(data, {"pending": time.time()})   # cleared when the page loads; see choose_frame
        win = webview.create_window(**supported(webview.create_window, k))
        try:
            if api is not None:
                api.attach(win)
            def on_loaded(*_a):
                loaded.set()
                if use_custom:
                    windowframe.save_settings(data, {"pending": None})
            win.events.loaded += on_loaded
        except Exception:  # noqa: BLE001
            loaded.set()
            if use_custom:
                windowframe.save_settings(data, {"pending": None})
        windowframe.STATE.update(mode="custom" if use_custom else "native",
                                 note=None if use_custom else why_not)
        if _plat().startswith("win"):
            windowframe.apply_dwm_later("Phantom Voices", theme=windowframe.load_settings(data).get("theme"))
        t0 = time.time()
        try:
            webview.start(**supported(webview.start, start_kw))
        except TypeError:
            webview.start()
        except Exception:  # noqa: BLE001
            if use_custom and not loaded.is_set():
                raise
            raise
        return loaded.is_set() or (time.time() - t0) > 8

    if custom:
        try:
            if not run(True):
                raise RuntimeError("the window closed before the page loaded")
            return True
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            why = f"The custom window frame could not start ({type(e).__name__}: {e}), so the standard frame is used."
            print("Window frame:", why)
            windowframe.save_settings(data, {"custom_frame": False, "pending": None, "fallback_reason": why})
            why_not = why
    run(False)
    return True


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    multiprocessing.freeze_support()
    _fix_std_streams()
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    os.environ["NO_BROWSER"] = "1"

    use_browser = "--browser" in argv or os.environ.get("VCS_BROWSER") == "1"
    headless = "--headless" in argv or os.environ.get("VCS_HEADLESS") == "1"

    try:
        srv, url = start_backend()
    except updater.StaleServerError as e:
        print(e)
        if sys.platform.startswith("win"):
            try:
                import ctypes
                ctypes.windll.user32.MessageBoxW(0, str(e), "Phantom Voices", 0x30)
            except Exception:  # noqa: BLE001
                pass
        return 1
    try:
        if headless:
            print("Headless mode: server is running. Press Ctrl+C to stop.")
            while True:
                time.sleep(3600)
        elif not use_browser:
            try:
                open_desktop_window(url)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                _fallback_message(url, e)
                use_browser = True
        if use_browser:
            webbrowser.open(url)
            try:
                _tk_running_window(url, lambda: stop_backend(srv))
            except Exception:  # noqa: BLE001
                print("No desktop toolkit for the status window. The server will keep running.")
                print("Press Ctrl+C to stop.")
                while True:
                    time.sleep(3600)
    except KeyboardInterrupt:
        print("Stopping…")
    finally:
        stop_backend(srv)


if __name__ == "__main__":
    main()
