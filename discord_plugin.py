"""Install or detect a virtual-microphone 'plugin' so Discord can hear the live voice changer.

Windows (1.4.5, fully automatic after one button press): download the official VB-Audio Cable pack
(donationware) from the official host, check the zip and the installer's Authenticode signature, extract it, and
run VBCABLE_Setup_x64.exe (or the x86 one) elevated with its documented silent switches `-i -h` through ONE Windows
UAC prompt. A UAC prompt cannot be skipped for a driver install, so that single approval is the only thing the
user does. (Windows itself may also show its own "Install this device software?" driver dialog on some PCs; no
installer can suppress that one.) Then the app waits for the CABLE devices to appear, refreshes its audio device
list, selects CABLE Input as the app's virtual-mic output, and, while Live runs, makes CABLE Output the Windows
default microphone (see mic_default.py) so Discord, whose Input Device is "Default" out of the box, picks it up.
Discord's own files are never touched. This replaces the older "never silent / click through the installer" flow:
Austin explicitly asked for it to be automated.
macOS: `brew install blackhole-2ch` if Homebrew is present, otherwise point at the official download.
Linux: the PulseAudio/PipeWire null sink already covers this; we only report detection.

Hooks can be injected so the Windows/macOS paths can be tested on Linux without faking success.
The silent switches `-i -h` are VB-Audio's own (forum.vb-audio.com, "VB-CABLE silent installation").
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlparse

# Official page lists Pack46 as "New Package" and Pack43 as "Old package" (verified 2026-12-03).
# Pack43's URL still works, but we use the current official pack.
VB_CABLE_ZIP = "https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack46.zip"
VB_CABLE_PAGE = "https://vb-audio.com/Cable"
ALLOWED_DOWNLOAD_HOSTS = {"download.vb-audio.com"}
ALLOWED_ZIP_PATH = re.compile(r"^/Download_CABLE/VBCABLE_Driver_Pack\d+\.zip$")
BLACKHOLE_PAGE = "https://existential.audio/blackhole/"
MAX_ZIP_BYTES = 40 * 1024 * 1024

# Filled in by server.py so auto-select can talk to the live audio router.
_router = None
_mic = None          # mic_default.DefaultMic, set by server.py
_live_probe = None   # callable -> bool, "is a Live session running right now"
_hooks = None  # test doubles; None means real OS
_job = {"step": "idle", "message": "", "error": None, "progress": None, "t": 0,
        "detected": False, "reboot_likely": False, "selected": None, "mic": None}
SILENT_ARGS = ("-i", "-h")          # VB-Audio's documented switches: install, hidden UI
POLL_SECONDS = 2.0
POLL_TRIES = 15                     # ~30 s for the new devices to show up
SIGNER_HINTS = ("burel vincent", "vb-audio")   # Authenticode subject of VB-Audio's installer (Vincent Burel)
_lock = threading.RLock()   # start_install() reads job_public() while holding it
_busy = False


def set_router(router):
    global _router
    _router = router


def set_default_mic(mic):
    global _mic
    _mic = mic


def set_live_probe(fn):
    global _live_probe
    _live_probe = fn


def set_hooks(hooks=None):
    """Replace platform/download/launch helpers. Pass None to restore the real ones."""
    global _hooks
    _hooks = hooks


# ------------------------------------------------------------------ platform helpers (overridable)
def _h():
    return _hooks or _RealHooks()


class _RealHooks:
    def os_name(self) -> str:
        if sys.platform.startswith("win"):
            return "windows"
        if sys.platform == "darwin":
            return "macos"
        return "linux"

    def is_64bit(self) -> bool:
        return (platform.machine() or "").lower() in {"amd64", "x86_64", "arm64", "aarch64"} or sys.maxsize > 2**32

    def which(self, name: str):
        return shutil.which(name)

    def download(self, url: str, dest: Path, progress_cb=None) -> Path:
        return download_official_zip(url, dest, progress_cb)

    def extract(self, zip_path: Path, dest: Path) -> Path:
        return safe_extract(zip_path, dest)

    def launch_elevated(self, exe: Path, args=SILENT_ARGS) -> int:
        return launch_elevated_windows(exe, args)

    def verify_signature(self, exe: Path):
        return verify_signature_windows(exe)

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def refresh_devices(self) -> None:
        if _router is not None and hasattr(_router, "refresh_devices"):
            _router.refresh_devices()

    def brew_install(self, formula: str) -> str:
        r = subprocess.run(["brew", "install", formula], capture_output=True, text=True, timeout=600)
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        if r.returncode != 0:
            raise RuntimeError(out[-1500:] or f"brew install {formula} failed (exit {r.returncode}).")
        return out

    def devices(self):
        if _router is None:
            return []
        return _router.devices()


# ------------------------------------------------------------------ URL / zip safety
def official_zip_url(url: str) -> str:
    u = urlparse((url or "").strip())
    host = (u.hostname or "").lower()
    if u.scheme != "https":
        raise ValueError("The driver can only be downloaded over https.")
    if host not in ALLOWED_DOWNLOAD_HOSTS:
        raise ValueError(f"Refusing to download from '{host or '(none)'}'. "
                         "Only the official host download.vb-audio.com is allowed.")
    if not ALLOWED_ZIP_PATH.match(u.path or ""):
        raise ValueError("That is not an official VB-Audio Cable driver pack URL.")
    return url


class _HostGuard(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        host = (urlparse(newurl).hostname or "").lower()
        if host not in ALLOWED_DOWNLOAD_HOSTS:
            raise urllib.error.URLError(
                f"Refusing to follow a redirect off the official VB-Audio host (got {host}).")
        official_zip_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_official_zip(url: str, dest: Path, progress_cb=None) -> Path:
    url = official_zip_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(_HostGuard())
    req = urllib.request.Request(url, headers={"User-Agent": "PhantomVoices (local app; fetching official VB-Audio Cable)"})
    with opener.open(req, timeout=60) as resp:
        final = official_zip_url(resp.geturl())
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "html" in ctype:
            raise RuntimeError("The official download URL returned a web page instead of a zip. Try again later.")
        total = int(resp.headers.get("Content-Length") or 0)
        if total > MAX_ZIP_BYTES:
            raise RuntimeError("The download is unexpectedly large; aborting.")
        got = 0
        with dest.open("wb") as out:
            while True:
                chunk = resp.read(64 * 1024)
                if not chunk:
                    break
                got += len(chunk)
                if got > MAX_ZIP_BYTES:
                    raise RuntimeError("The download exceeded the size limit; aborting.")
                out.write(chunk)
                if progress_cb and total:
                    progress_cb(min(99, int(got * 100 / total)))
    # zip magic
    with dest.open("rb") as f:
        mag = f.read(2)
    if mag != b"PK":
        dest.unlink(missing_ok=True)
        raise RuntimeError("The downloaded file is not a zip archive. Nothing was installed.")
    if progress_cb:
        progress_cb(100)
    return dest


def safe_extract(zip_path: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as z:
        if z.testzip() is not None:
            raise RuntimeError("The downloaded zip failed its integrity check.")
        for info in z.infolist():
            name = info.filename.replace("\\", "/")
            parts = Path(name).parts
            if name.startswith("/") or any(p == ".." for p in parts):
                raise RuntimeError(f"Refusing to extract an unsafe path from the zip ({info.filename}).")
            target = (dest / name).resolve()
            if target != dest and dest not in target.parents:
                raise RuntimeError(f"Refusing to extract an unsafe path from the zip ({info.filename}).")
        z.extractall(dest)
    return dest


def find_setup_exe(root: Path, is_64bit: bool = True) -> Path:
    exes = [p for p in root.rglob("*.exe") if p.is_file()]
    names = {p.name.lower(): p for p in exes}
    if is_64bit:
        for n in ("vbcable_setup_x64.exe", "vbcable_setup64.exe"):
            if n in names:
                return names[n]
    else:
        for n in ("vbcable_setup.exe", "vbcable_setup_x86.exe", "vbcable_setup32.exe"):
            if n in names:
                return names[n]
    raise FileNotFoundError(
        "The official zip did not contain the expected VBCABLE_Setup installer "
        f"({'64-bit' if is_64bit else '32-bit'}). Nothing was launched."
    )


def _ps_quote(path: str) -> str:
    return "'" + path.replace("'", "''") + "'"


def launch_elevated_windows(exe: Path, args=SILENT_ARGS) -> int:
    """Run the official installer elevated (one UAC prompt), hidden, and wait for it. Returns its exit code.

    The installer must start in its own folder (it looks for the .inf/.sys/.cat files next to itself).
    Raises RuntimeError when the UAC prompt is declined or the installer cannot start."""
    arglist = ",".join(_ps_quote(a) for a in args)
    script = (
        "$ErrorActionPreference='Stop'; "
        "try { $p = Start-Process -FilePath " + _ps_quote(str(exe)) +
        " -ArgumentList " + arglist +
        " -WorkingDirectory " + _ps_quote(str(Path(exe).parent)) +
        " -Verb RunAs -PassThru -Wait; exit $p.ExitCode } "
        "catch { [Console]::Error.WriteLine('LAUNCH_FAILED: ' + $_.Exception.Message); exit 1 }"
    )
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, creationflags=flags)
    err = (r.stderr or "").strip()
    if "LAUNCH_FAILED" in err:
        raise RuntimeError(
            "The installer did not start. The Windows security prompt was probably declined, which is needed to install "
            "a driver. Click the button again and choose Yes. (" + err.replace("LAUNCH_FAILED:", "").strip()[:300] + ")"
        )
    return r.returncode


def check_signature_output(text: str):
    """Parse `Status|Subject` printed by verify_signature_windows. Returns (ok, detail)."""
    status, _, subject = (text or "").strip().partition("|")
    if status.strip().lower() != "valid":
        return False, f"signature status: {status.strip() or 'unknown'}"
    if not any(h in subject.lower() for h in SIGNER_HINTS):
        return False, f"unexpected signer: {subject.strip()[:120]}"
    return True, subject.strip()


def verify_signature_windows(exe: Path):
    script = ("$s = Get-AuthenticodeSignature -LiteralPath " + _ps_quote(str(exe)) +
              "; $sub = ''; if ($s.SignerCertificate) { $sub = $s.SignerCertificate.Subject }; "
              "Write-Output ($s.Status.ToString() + '|' + $sub)")
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
                       capture_output=True, text=True, timeout=120,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return check_signature_output(r.stdout)


# ------------------------------------------------------------------ detection + status
def _match(devs, *frags):
    for d in devs:
        hay = (d.get("name") or "") + " " + (d.get("raw") or "")
        low = hay.lower()
        if all(f.lower() in low for f in frags):
            return d
    return None


def _strict_cable_render(devs):
    """A playback device that is VB-Cable's input side (not the 16-channel or Voicemeeter ones)."""
    d = _match(devs, "cable input")
    if d:
        return d
    for d in devs:
        low = ((d.get("name") or "") + " " + (d.get("raw") or "")).lower()
        if "virtual cable" in low and "16 ch" not in low:
            return d
    return None


def detect_virtual(devs=None, strict: bool = False) -> dict:
    devs = list(devs if devs is not None else _h().devices())
    osn = _h().os_name()
    found = None
    kind = "none"
    if osn == "windows":
        found = _strict_cable_render(devs)
        if not found and not strict:
            found = _match(devs, "vb-audio") or _match(devs, "cable")
        kind = "vb-cable" if found else "none"
    elif osn == "macos":
        found = _match(devs, "blackhole")
        kind = "blackhole" if found else "none"
    else:
        found = _match(devs, "voice_clone_mic") or next((d for d in devs if d.get("virtual")), None)
        kind = "pulse-null-sink" if found else "none"
    name = (found or {}).get("name")
    if found:
        status = f"Virtual mic: {name} - ready"
    else:
        status = "Virtual mic: not found, see setup"
    return {"detected": bool(found), "device": found, "kind": kind, "virtual_status": status,
            "detected_name": name}


def discord_input_for(osn: str) -> str:
    return {
        "windows": "CABLE Output (VB-Audio Virtual Cable)",
        "macos": "BlackHole 2ch",
        "linux": "Monitor of Voice_Clone_Mic (or Voice_Clone_Mic_Input)",
    }[osn]


def app_output_for(osn: str) -> str:
    return {
        "windows": "CABLE Input",
        "macos": "BlackHole 2ch",
        "linux": "Voice_Clone_Mic",
    }[osn]


def status() -> dict:
    osn = _h().os_name()
    det = detect_virtual()
    brew = _h().which("brew") if osn == "macos" else None
    info = {
        "os": osn,
        "detected": det["detected"],
        "detected_name": det["detected_name"],
        "virtual_status": det["virtual_status"],
        "plugin": det["kind"],
        "discord_input": discord_input_for(osn),
        "app_output": app_output_for(osn),
        "can_auto_install": (osn == "windows") or (osn == "macos" and bool(brew)),
        "brew": bool(brew),
        "vb_audio_page": VB_CABLE_PAGE,
        "vb_audio_zip": VB_CABLE_ZIP,
        "blackhole_page": BLACKHOLE_PAGE,
        "job": job_public(),
    }
    if osn == "windows":
        mic = _mic.public() if _mic is not None else {"enabled": False}
        info["blurb"] = (
            f"Everything is set up for you. This app’s Virtual mic output is “{info['app_output']}”"
            + (f", and while Live runs Windows uses “{info['discord_input']}” as the default microphone, so Discord hears the converted voice "
               "as long as its Input Device is set to “Default” (Discord’s default). "
               "If your Discord is pinned to a specific microphone, choose “Default” (or "
               f"“{info['discord_input']}”) once in Discord → Settings → Voice & Video. "
               "Your own microphone is put back when Live stops or the app closes. "
               if mic.get("enabled") else
               f". The automatic default-microphone switch is off in Settings, so in Discord → Settings → Voice & Video set Input Device to “{info['discord_input']}”. ")
            + "VB-Audio Cable is donationware (please support the author at vb-audio.com/Cable)."
        )
        info["install_label"] = "Set up Discord audio (one click)"
        info["install_note"] = (
            "One click does it all: downloads the official VB-Audio Cable driver, checks it, installs it, and sets up this app. "
            "Windows will ask you to approve one security prompt (UAC), because installing a driver needs it. Click Yes and wait."
        )
        info["auto_default_mic"] = mic
    elif osn == "macos":
        info["blurb"] = (
            f"In Discord → Settings → Voice & Video, set Input Device to “{info['discord_input']}”. "
            f"In this app, set Virtual mic output to “{info['app_output']}”."
        )
        info["install_label"] = "Install Discord audio plugin"
        info["install_note"] = (
            "Uses Homebrew (`brew install blackhole-2ch`) if it is installed; otherwise you will get a link to download BlackHole."
        )
    else:
        info["blurb"] = (
            f"Linux already uses a PulseAudio / PipeWire virtual microphone (no extra plugin to download). "
            f"In Discord → Settings → Voice & Video, set Input Device to “{info['discord_input']}”. "
            f"In this app, set Virtual mic output to “{info['app_output']}”. "
            "If nothing is detected, run.sh can create Voice_Clone_Mic for you."
        )
        info["install_label"] = "Check virtual microphone"
        info["install_note"] = "No extra driver is downloaded on Linux; this only reports whether the virtual mic is already set up."
    return info


def job_public() -> dict:
    with _lock:
        return {k: _job[k] for k in ("step", "message", "error", "progress", "detected", "reboot_likely", "selected", "mic")}


def _set_job(**kw):
    with _lock:
        _job.update(kw)
        _job["t"] = time.time()


def start_install() -> dict:
    global _busy
    with _lock:
        if _busy:
            return {"started": False, "job": job_public(), "detail": "An install or check is already running."}
        _busy = True
    _set_job(step="starting", message="Starting…", error=None, progress=None,
             detected=False, reboot_likely=False, selected=None, mic=None)
    threading.Thread(target=_run_install, daemon=True).start()
    return {"started": True, "job": job_public()}


def _auto_select(prefer: str):
    if _router is None:
        return None
    devs = _h().devices()
    d = _match(devs, prefer)
    if not d and prefer == "cable input":
        d = _strict_cable_render(devs)
    if not d:
        rec = None
        # fall back to router's recommender if the exact name is not in our list yet
        try:
            rec_id = _router._recommend(devs)
            d = next((x for x in devs if x["id"] == rec_id), None)
        except Exception:  # noqa: BLE001
            d = None
        if not d:
            return None
    _router.configure(virtual_device=d["id"])
    return d


def _run_install():
    global _busy
    try:
        osn = _h().os_name()
        if osn == "windows":
            _install_windows()
        elif osn == "macos":
            _install_macos()
        else:
            _check_linux()
    except Exception as e:  # noqa: BLE001
        _set_job(step="error", error=str(e), message="The plugin could not be installed.", progress=None)
    finally:
        _busy = False


def _live_running() -> bool:
    try:
        return bool(_live_probe and _live_probe())
    except Exception:  # noqa: BLE001
        return False


def _windows_mic_text(mic_res) -> str:
    """The sentence(s) about the Discord microphone for the final message."""
    out_name = discord_input_for("windows")
    if _mic is not None and not _mic.enabled():
        return (f"The automatic default-microphone switch is off in Settings, so in Discord → Settings → Voice & Video "
                f"set Input Device to “{out_name}”.")
    base = ("Discord will hear the converted voice while Live is running: this app makes “CABLE Output” the Windows default "
            "microphone when Live starts and puts your own microphone back when Live stops or the app closes. "
            "That works because Discord’s Input Device is “Default” out of the box. "
            f"If your Discord is pinned to a specific microphone, choose “Default” (or “{out_name}”) once in Discord → Settings → Voice & Video.")
    if mic_res and mic_res.get("ok") is False:
        base += " (Could not switch the Windows default right now: " + (mic_res.get("message") or "")[:160] + ")"
    return base


def _install_windows():
    work = None
    try:
        _set_job(step="checking", message="Checking whether VB-Audio Cable is already installed…", progress=2)
        _h().refresh_devices()
        if detect_virtual(strict=True)["detected"]:
            _set_job(step="detecting", message="VB-Audio Cable is already installed. Nothing to download.", progress=85)
            _finish_windows(already=True)
            return
        work = Path(tempfile.mkdtemp(prefix="vcs-vbcable-"))
        _set_job(step="downloading", message="Downloading the official VB-Audio Cable driver…", progress=3)
        zpath = work / "VBCABLE_Driver_Pack.zip"

        def cb(pct):
            _set_job(progress=3 + int(pct * 0.37), message=f"Downloading the official VB-Audio Cable driver… {pct}%")
        _h().download(VB_CABLE_ZIP, zpath, cb)
        _set_job(step="extracting", message="Extracting the official driver pack…", progress=42)
        extracted = work / "pack"
        _h().extract(zpath, extracted)
        exe = find_setup_exe(extracted, is_64bit=_h().is_64bit())
        _set_job(step="verifying", message="Checking the installer’s digital signature (VB-Audio)…", progress=50)
        good, detail = _h().verify_signature(exe)
        if not good:
            raise RuntimeError("The downloaded installer is not signed by VB-Audio (" + detail + "). Nothing was installed.")
        _set_job(step="installing", progress=55,
                 message="Installing the audio driver. Windows will show ONE security prompt: click Yes. "
                         "(If Windows then asks “Install this device software?”, choose Install.) Please wait…")
        rc = _h().launch_elevated(exe, SILENT_ARGS)
        _finish_windows(already=False, installer_rc=rc)
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)


def _cable_ready():
    """(render_found, capture_found) after a device-list refresh."""
    _h().refresh_devices()
    render = detect_virtual(strict=True)
    capture = True
    if _mic is not None and _mic.available():
        try:
            capture = _mic._find_target() is not None
        except Exception:  # noqa: BLE001
            capture = False
    return render, capture


def _finish_windows(already: bool, installer_rc=None):
    _set_job(step="detecting", message="Waiting for the CABLE audio devices to appear…", progress=85)
    render, capture = {"detected": False}, False
    for n in range(POLL_TRIES):
        render, capture = _cable_ready()
        if render["detected"] and capture:
            break
        if n < POLL_TRIES - 1:
            _set_job(progress=85 + min(7, n // 2), message="Waiting for the CABLE audio devices to appear…")
            _h().sleep(POLL_SECONDS)
    if not render["detected"]:
        _set_job(step="need_reboot", detected=False, reboot_likely=True, selected=None, progress=None,
                 message=(
                     "The installer finished, but Windows has not listed “CABLE Input” yet after waiting about 30 seconds. "
                     "A restart is needed for Windows to finish adding the audio device. Please restart your PC, then open this app "
                     "again and click the button once more — it will pick up where it left off. "
                     + (f"(The installer reported exit code {installer_rc}.) " if installer_rc not in (0, None) else "")
                     + "VB-Audio Cable is donationware: " + VB_CABLE_PAGE + "."
                 ))
        return
    _set_job(step="configuring", message="Setting up this app’s audio…", progress=94)
    selected = _auto_select("cable input")
    name = (selected or render["device"])["name"]
    mic_res = None
    if _mic is not None and _mic.enabled() and _live_running():
        mic_res = _mic.apply()          # Live is already running: switch the default right away
    _set_job(step="done", detected=True, reboot_likely=False, selected=name, progress=100, mic=mic_res,
             message=(
                 ("VB-Audio Cable was already installed. " if already else "VB-Audio Cable is installed. ")
                 + f"This app’s virtual-mic output is now “{name}”. "
                 + _windows_mic_text(mic_res)
                 + " VB-Audio Cable is donationware — please consider supporting the author at " + VB_CABLE_PAGE + "."
             ))


def _install_macos():
    if not _h().which("brew"):
        _set_job(step="need_manual", detected=False, reboot_likely=False,
                 message=(
                     "Homebrew was not found, so BlackHole cannot be installed automatically. "
                     f"Download BlackHole 2ch from {BLACKHOLE_PAGE}, install it, then come back and click the button again to verify. "
                     f"In Discord, set Input Device to “{discord_input_for('macos')}”."
                 ))
        return
    _set_job(step="installing", message="Running `brew install blackhole-2ch`…")
    out = _h().brew_install("blackhole-2ch")
    time.sleep(0.5)
    det = detect_virtual()
    if det["detected"]:
        selected = _auto_select("blackhole")
        name = (selected or det["device"])["name"]
        _set_job(step="done", detected=True, selected=name,
                 message=(
                     f"BlackHole is installed and “{name}” is selected as this app’s virtual mic output. "
                     f"In Discord, set Input Device to “{discord_input_for('macos')}”."
                 ))
        return
    # brew reported success or at least returned, but we cannot see the device
    _set_job(step="need_reboot", detected=False, reboot_likely=True,
             message=(
                 "Homebrew finished, but this app cannot confirm that “BlackHole 2ch” is available yet. "
                 "You may need to approve a system extension in System Settings and/or log out. "
                 "This is not reported as a success until the device is visible. "
                 f"When it appears, pick “{app_output_for('macos')}” here and “{discord_input_for('macos')}” in Discord. "
                 + (out[-400:] if out else "")
             ))


def _check_linux():
    det = detect_virtual()
    if det["detected"]:
        selected = _auto_select("voice_clone_mic")
        name = (selected or det["device"])["name"]
        _set_job(step="done", detected=True, selected=name,
                 message=(
                     f"No extra plugin is needed on Linux. The virtual microphone “{name}” is already set up and selected. "
                     f"In Discord, set Input Device to “{discord_input_for('linux')}”."
                 ))
        return
    _set_job(step="missing", detected=False,
             message=(
                 "No extra plugin is downloaded on Linux — a PulseAudio / PipeWire virtual mic is used instead, "
                 "and none is detected right now. Run ./run.sh (it can create Voice_Clone_Mic), or use the "
                 "command in the setup section, then click the button again. "
                 f"In Discord, set Input Device to “{discord_input_for('linux')}”."
             ))
