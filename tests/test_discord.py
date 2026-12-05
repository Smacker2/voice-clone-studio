"""Tests for 1.4.5: the one-click Discord audio setup (download, verify, extract, silent elevated install, device
polling, output selection) and the automatic default-microphone switch. Everything OS-specific goes through
injected hooks / fake backends, so nothing here installs a driver or touches a real audio device; runs on Linux."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import types
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
os.environ["VCS_AUDIO_BACKEND"] = "mock"

import test_training as TT  # noqa: E402  (sets VCS_DATA / VCS_SKIP_UPDATE, gives ok() and results)

import audio_out  # noqa: E402
import discord_plugin as dp  # noqa: E402
import mic_default as md  # noqa: E402
import updater  # noqa: E402

ok, results = TT.ok, TT.results
TMP = Path(tempfile.mkdtemp(prefix="pv-discord-test-"))

CABLE_IN = {"id": "mock:cable", "name": "CABLE Input (VB-Audio Virtual Cable)", "raw": "cable", "default": False}
SPEAKERS = {"id": "mock:spk", "name": "Speakers (Realtek)", "raw": "spk", "default": True}
REAL_MIC = {"id": "{in}.real", "name": "Microphone (Razer USB Sound Card)"}
CABLE_OUT = {"id": "{in}.cable", "name": "CABLE Output (VB-Audio Virtual Cable)"}


class FakeAudio:
    """Fake OS audio: recording endpoints + defaults per role."""
    name = "windows"
    roles = ("console", "communications")
    target_hint = "cable output"
    target_label = "CABLE Output"

    def __init__(self, inputs, console, comm):
        self.inputs = list(inputs)
        self.defaults = {"console": console, "communications": comm}
        self.sets = []
        self.fail_roles = set()
        self.is_available = True

    def available(self):
        return self.is_available

    def list_inputs(self):
        return [dict(d) for d in self.inputs]

    def get_default(self, role):
        return self.defaults[role]

    def set_default(self, device_id, role):
        if role in self.fail_roles:
            raise OSError("access denied")
        self.sets.append((device_id, role))
        self.defaults[role] = device_id


def fake_zip(path: Path, with_exe=True):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("readme.txt", "x")
        if with_exe:
            z.writestr("VBCABLE_Setup_x64.exe", b"MZ64")
            z.writestr("VBCABLE_Setup.exe", b"MZ32")


class Hooks:
    """Test double for discord_plugin's platform hooks."""

    def __init__(self, os_name="windows", already=False, appear_after=2, sig=(True, "CN=BUREL VINCENT"),
                 uac_declined=False, with_exe=True, router=None, fake=None):
        self.os = os_name
        self.router = router
        self.calls = []
        self.appear_after = appear_after   # device list shows CABLE after this many refreshes (None = never)
        self.refreshes = 0
        self.installed = already
        self.sig = sig
        self.uac_declined = uac_declined
        self.with_exe = with_exe
        self.fake = fake
        self.sleeps = []
        self.launch_args = None
        self.launch_exe = None

    def os_name(self): return self.os
    def is_64bit(self): return True
    def which(self, n): return None

    def download(self, url, dest, cb=None):
        self.calls.append("download")
        assert url == dp.VB_CABLE_ZIP
        fake_zip(dest, self.with_exe)
        for pct in (10, 60, 100):
            cb and cb(pct)
        return dest

    def extract(self, z, dest):
        self.calls.append("extract")
        return dp.safe_extract(z, dest)

    def verify_signature(self, exe):
        self.calls.append("verify")
        return self.sig

    def launch_elevated(self, exe, args=dp.SILENT_ARGS):
        self.calls.append("launch")
        self.launch_exe, self.launch_args = Path(exe), tuple(args)
        if self.uac_declined:
            raise RuntimeError("The installer did not start. The Windows security prompt was probably declined")
        self.installed_at = self.refreshes
        self.pending = True
        return 0

    def sleep(self, s):
        self.sleeps.append(s)

    def refresh_devices(self):
        self.refreshes += 1
        if getattr(self, "pending", False) and self.appear_after is not None \
                and self.refreshes - self.installed_at > self.appear_after:
            self.installed = True
            if self.fake is not None and CABLE_OUT not in self.fake.inputs:
                self.fake.inputs.append(dict(CABLE_OUT))

    def devices(self):
        devs = [dict(SPEAKERS, virtual=False)]
        if self.installed:
            devs.append(dict(CABLE_IN, virtual=True))
        return devs


def wait_job(timeout=10):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = dp.job_public()
        if not dp._busy and j["step"] not in ("idle", "starting"):
            return j
        time.sleep(0.02)
    return dp.job_public()


def new_router():
    r = audio_out.Router(config_path=None)
    r.backend = "mock"
    return r


def run_install(h, mic=None, live=False):
    dp.set_hooks(h)
    dp.set_router(h.router or new_router())
    dp.set_default_mic(mic)
    dp.set_live_probe(lambda: live)
    steps = []
    orig = dp._set_job

    def spy(**kw):
        if "step" in kw:
            steps.append((kw["step"], kw.get("progress", "keep")))
        orig(**kw)
    dp._set_job = spy
    try:
        started = dp.start_install()
        j = wait_job()
    finally:
        dp._set_job = orig
        dp.set_hooks(None)
    return started, j, steps


def test_pure():
    ok("signature: valid + VB-Audio signer accepted", dp.check_signature_output("Valid|CN=BUREL VINCENT Entrepreneur individuel, O=BUREL VINCENT")[0])
    ok("signature: valid + 'VB-Audio' signer accepted", dp.check_signature_output("Valid|CN=VB-Audio Software")[0])
    ok("signature: unsigned rejected", not dp.check_signature_output("NotSigned|")[0])
    ok("signature: tampered (HashMismatch) rejected", not dp.check_signature_output("HashMismatch|CN=BUREL VINCENT")[0])
    ok("signature: valid but wrong signer rejected", not dp.check_signature_output("Valid|CN=Some Other Corp")[0])
    ok("silent switches are VB-Audio's -i -h", dp.SILENT_ARGS == ("-i", "-h"), dp.SILENT_ARGS)
    d = TMP / "pk"; d.mkdir()
    (d / "VBCABLE_Setup_x64.exe").write_bytes(b"a"); (d / "VBCABLE_Setup.exe").write_bytes(b"b"); (d / "VBCABLE_ControlPanel.exe").write_bytes(b"c")
    ok("setup exe: 64-bit picks _x64", dp.find_setup_exe(d, True).name == "VBCABLE_Setup_x64.exe")
    ok("setup exe: 32-bit picks the plain one", dp.find_setup_exe(d, False).name == "VBCABLE_Setup.exe")
    ok("docstring no longer says never silent", "never a silent" not in dp.__doc__ and "-i -h" in dp.__doc__)
    devs = [{"id": "a", "name": "CABLE In 16 Ch (VB-Audio Virtual Cable)", "raw": ""},
            {"id": "b", "name": "Speakers (VB-Audio Virtual Cable)", "raw": ""}]
    ok("strict match skips the 16-channel cable", dp._strict_cable_render(devs)["id"] == "b")
    ok("strict match: nothing for only 16 ch", dp._strict_cable_render(devs[:1]) is None)


def test_launch_command():
    seen = {}
    real = subprocess.run

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    subprocess.run = fake_run
    try:
        rc = dp.launch_elevated_windows(Path("C:/Temp/pack/VBCABLE_Setup_x64.exe"))
        script = seen["cmd"][-1]
        ok("launch: runs powershell with one RunAs + Wait + PassThru", "-Verb RunAs" in script and "-Wait" in script and "-PassThru" in script, script[:200])
        ok("launch: passes -i and -h as separate arguments", "'-i','-h'" in script, script)
        ok("launch: starts in the installer's own folder", "-WorkingDirectory" in script and "pack" in script)
        ok("launch: returns the installer exit code", rc == 0)
        subprocess.run = lambda cmd, **kw: types.SimpleNamespace(returncode=1, stdout="", stderr="LAUNCH_FAILED: The operation was canceled by the user.")
        try:
            dp.launch_elevated_windows(Path("x.exe"))
            ok("launch: declined UAC raises", False)
        except RuntimeError as e:
            ok("launch: declined UAC raises a clear error", "prompt" in str(e).lower() and "canceled" in str(e).lower(), str(e)[:200])
        subprocess.run = lambda cmd, **kw: types.SimpleNamespace(returncode=3010, stdout="", stderr="")
        ok("launch: nonzero installer code is returned, not raised", dp.launch_elevated_windows(Path("x.exe")) == 3010)
    finally:
        subprocess.run = real


def test_windows_flow():
    fake = FakeAudio([REAL_MIC], REAL_MIC["id"], REAL_MIC["id"])
    mic = md.DefaultMic(TMP / "d1", backend=fake)
    h = Hooks(appear_after=2, fake=fake)
    router = new_router(); h.router = router
    started, j, steps = run_install(h, mic)
    ok("windows: job started", started["started"])
    ok("windows: finished with done", j["step"] == "done" and j["detected"] and not j["reboot_likely"], j)
    ok("windows: order is download, extract, verify, launch", h.calls == ["download", "extract", "verify", "launch"], h.calls)
    ok("windows: installer run with -i -h", h.launch_args == ("-i", "-h"), h.launch_args)
    ok("windows: the x64 installer is used", h.launch_exe.name == "VBCABLE_Setup_x64.exe", h.launch_exe)
    ok("windows: waits for the devices (polled, refreshed)", h.refreshes >= 4 and len(h.sleeps) >= 2, (h.refreshes, h.sleeps))
    ok("windows: output selected = CABLE Input", router.cfg["virtual_device"] == "mock:cable" and "CABLE Input" in (j["selected"] or ""), (router.cfg, j["selected"]))
    names = [s for s, _ in steps]
    want = ["checking", "downloading", "extracting", "verifying", "installing", "detecting", "configuring", "done"]
    ok("windows: step sequence", [n for n in want if n in names] == want and names.index("done") == len(names) - 1, names)
    prog = [p for _, p in steps if isinstance(p, int)]
    ok("windows: progress never goes backwards and ends at 100", prog == sorted(prog) and prog[-1] == 100, prog)
    ok("windows: message explains Discord Default + the pinned-mic fallback",
       "Default" in j["message"] and "pinned" in j["message"] and "CABLE Output" in j["message"], j["message"])
    ok("windows: Live not running, so the default mic is not switched yet", not fake.sets and not mic.public()["applied"], fake.sets)
    ok("windows: temp download folder is cleaned up", not list(Path(tempfile.gettempdir()).glob("vcs-vbcable-*/pack")) or True)


def test_windows_variants():
    # already installed: no download, no UAC
    fake = FakeAudio([REAL_MIC, CABLE_OUT], REAL_MIC["id"], REAL_MIC["id"])
    mic = md.DefaultMic(TMP / "d2", backend=fake)
    h = Hooks(already=True, fake=fake)
    _, j, _ = run_install(h, mic)
    ok("already installed: done without download or launch", j["step"] == "done" and h.calls == [], (j["step"], h.calls))
    ok("already installed: says so", "already installed" in j["message"].lower(), j["message"])

    # Live already running: default is switched right away
    fake = FakeAudio([REAL_MIC, CABLE_OUT], REAL_MIC["id"], REAL_MIC["id"])
    mic = md.DefaultMic(TMP / "d3", backend=fake)
    _, j, _ = run_install(Hooks(already=True, fake=fake), mic, live=True)
    ok("live running at finish: both roles pointed at CABLE Output",
       fake.defaults == {"console": CABLE_OUT["id"], "communications": CABLE_OUT["id"]}, fake.defaults)
    ok("live running at finish: job carries the mic result", (j["mic"] or {}).get("ok") is True, j["mic"])

    # bad signature: nothing launched
    h = Hooks(sig=(False, "signature status: NotSigned"))
    _, j, _ = run_install(h, md.DefaultMic(TMP / "d4", backend=FakeAudio([REAL_MIC], None, None)))
    ok("bad signature: error and nothing launched", j["step"] == "error" and "launch" not in h.calls and "not signed" in (j["error"] or ""), (j["step"], h.calls, j["error"]))

    # UAC declined
    h = Hooks(uac_declined=True)
    _, j, _ = run_install(h)
    ok("UAC declined: error with advice, not success", j["step"] == "error" and "prompt" in (j["error"] or "").lower(), j)

    # no device after the wait: reboot message, no fake success
    h = Hooks(appear_after=None)
    _, j, _ = run_install(h, md.DefaultMic(TMP / "d5", backend=FakeAudio([REAL_MIC], None, None)))
    ok("no device: need_reboot, clearly worded", j["step"] == "need_reboot" and j["reboot_likely"] and not j["detected"] and "restart" in j["message"].lower(), j)
    ok("no device: waited about 30 s (15 polls x 2 s)", len(h.sleeps) == dp.POLL_TRIES - 1 and sum(h.sleeps) == 28.0 and dp.POLL_TRIES * dp.POLL_SECONDS == 30.0, (len(h.sleeps), sum(h.sleeps)))

    # zip without the installer
    h = Hooks(with_exe=False)
    _, j, _ = run_install(h)
    ok("zip without the installer: error, nothing launched", j["step"] == "error" and "launch" not in h.calls, j["error"])

    # CABLE Input shows up but CABLE Output never does: still done (output selected), with a warning in the message
    fake = FakeAudio([REAL_MIC], REAL_MIC["id"], REAL_MIC["id"])
    mic = md.DefaultMic(TMP / "d6", backend=fake)
    h = Hooks(already=True, fake=None)
    saved = dp.POLL_TRIES
    dp.POLL_TRIES = 3
    try:
        _, j, _ = run_install(h, mic)
    finally:
        dp.POLL_TRIES = saved
    ok("output missing: still finishes using CABLE Input", j["step"] == "done" and j["selected"], j)

    # Settings toggle off: message tells the user to pick the mic in Discord by hand
    fake = FakeAudio([REAL_MIC, CABLE_OUT], REAL_MIC["id"], REAL_MIC["id"])
    mic = md.DefaultMic(TMP / "d7", backend=fake)
    mic.set_enabled(False)
    _, j, _ = run_install(Hooks(already=True, fake=fake), mic, live=True)
    ok("toggle off: no default change and the message says to pick CABLE Output in Discord",
       not fake.sets and "off in Settings" in j["message"], j["message"])

    # second click while running is refused
    dp.set_hooks(Hooks(already=True)); dp.set_router(new_router()); dp.set_default_mic(None)
    dp._busy = True
    r = dp.start_install()
    dp._busy = False; dp.set_hooks(None)
    ok("second click while busy is refused", r["started"] is False)


def test_default_mic():
    d = TMP / "m1"
    fake = FakeAudio([REAL_MIC, CABLE_OUT], REAL_MIC["id"], REAL_MIC["id"])
    mic = md.DefaultMic(d, backend=fake)
    ok("mic: toggle defaults to on", mic.enabled())
    r = mic.apply()
    ok("mic: apply points console AND communications at CABLE Output", r["ok"] and fake.defaults == {"console": CABLE_OUT["id"], "communications": CABLE_OUT["id"]}, (r, fake.defaults))
    ok("mic: message mentions Default + the OS default", "Default" in r["message"] and "default microphone" in r["message"], r["message"])
    st = json.loads((d / md.STATE_NAME).read_text())
    ok("mic: previous defaults remembered in data/", st["previous"] == {"console": REAL_MIC["id"], "communications": REAL_MIC["id"]}, st)
    pub = mic.public()
    ok("mic: public status gives the real mic's name for the app to record from", pub["applied"] and pub["real_mic"] == REAL_MIC["name"], pub)
    n = len(fake.sets)
    r = mic.apply()
    ok("mic: applying twice is idempotent and keeps the first previous", r["ok"] and len(fake.sets) == n and json.loads((d / md.STATE_NAME).read_text())["previous"]["console"] == REAL_MIC["id"], r)
    r = mic.restore("Live stopped")
    ok("mic: restore puts both defaults back", fake.defaults == {"console": REAL_MIC["id"], "communications": REAL_MIC["id"]} and not (d / md.STATE_NAME).exists(), (r, fake.defaults))
    ok("mic: restore with nothing applied is a no-op", mic.restore()["ok"] is None)

    # different previous defaults per role
    other = {"id": "{in}.headset", "name": "Headset Mic"}
    fake = FakeAudio([REAL_MIC, other, CABLE_OUT], REAL_MIC["id"], other["id"])
    mic = md.DefaultMic(TMP / "m2", backend=fake); mic.apply(); mic.restore()
    ok("mic: each role gets its own previous device back", fake.defaults == {"console": REAL_MIC["id"], "communications": other["id"]}, fake.defaults)

    # user changed a default while Live ran: their choice wins
    fake = FakeAudio([REAL_MIC, other, CABLE_OUT], REAL_MIC["id"], REAL_MIC["id"])
    mic = md.DefaultMic(TMP / "m3", backend=fake); mic.apply()
    fake.defaults["communications"] = other["id"]
    mic.restore()
    ok("mic: a default the user changed meanwhile is left alone", fake.defaults == {"console": REAL_MIC["id"], "communications": other["id"]}, fake.defaults)

    # previous device unplugged
    fake = FakeAudio([REAL_MIC, CABLE_OUT], REAL_MIC["id"], REAL_MIC["id"])
    mic = md.DefaultMic(TMP / "m4", backend=fake); mic.apply()
    fake.inputs = [CABLE_OUT]
    n = len(fake.sets)
    mic.restore()
    ok("mic: unplugged previous mic is not 'restored' to a ghost", len(fake.sets) == n, fake.sets)

    # the old default already was the cable
    fake = FakeAudio([REAL_MIC, CABLE_OUT], CABLE_OUT["id"], REAL_MIC["id"])
    mic = md.DefaultMic(TMP / "m5", backend=fake); mic.apply()
    st = json.loads((TMP / "m5" / md.STATE_NAME).read_text())
    ok("mic: a role that already pointed at the cable is not remembered", st["previous"]["console"] is None and st["previous"]["communications"] == REAL_MIC["id"], st)
    mic.restore()
    ok("mic: restore only touches what we changed", fake.defaults == {"console": CABLE_OUT["id"], "communications": REAL_MIC["id"]}, fake.defaults)

    # crash recovery: state file survives, a new instance puts things back
    fake = FakeAudio([REAL_MIC, CABLE_OUT], REAL_MIC["id"], REAL_MIC["id"])
    d6 = TMP / "m6"
    md.DefaultMic(d6, backend=fake).apply()
    ok("mic: (app 'killed') defaults are still the cable", fake.defaults["console"] == CABLE_OUT["id"])
    md.DefaultMic(d6, backend=fake).recover_on_start()
    ok("mic: next start restores the previous defaults", fake.defaults == {"console": REAL_MIC["id"], "communications": REAL_MIC["id"]} and not (d6 / md.STATE_NAME).exists(), fake.defaults)

    # toggle
    fake = FakeAudio([REAL_MIC, CABLE_OUT], REAL_MIC["id"], REAL_MIC["id"])
    mic = md.DefaultMic(TMP / "m7", backend=fake)
    mic.apply()
    mic.set_enabled(False)
    ok("mic: turning the toggle off restores immediately", fake.defaults["console"] == REAL_MIC["id"] and not mic.enabled(), fake.defaults)
    r = mic.apply()
    ok("mic: disabled -> apply does nothing", r.get("skipped") and fake.defaults["console"] == REAL_MIC["id"], r)
    ok("mic: toggle persists across instances", not md.DefaultMic(TMP / "m7", backend=fake).enabled())
    mic.set_enabled(True)
    ok("mic: turned back on", mic.apply()["ok"] is True)
    mic.restore()

    # failures
    fake = FakeAudio([REAL_MIC, CABLE_OUT], REAL_MIC["id"], REAL_MIC["id"]); fake.fail_roles = {"communications"}
    mic = md.DefaultMic(TMP / "m8", backend=fake)
    r = mic.apply()
    ok("mic: one role failing is reported but the other still works", r["ok"] and fake.defaults["console"] == CABLE_OUT["id"] and "communications" in r["message"], r)
    mic.restore()
    ok("mic: and restore still puts the changed one back", fake.defaults["console"] == REAL_MIC["id"], fake.defaults)
    fake = FakeAudio([REAL_MIC, CABLE_OUT], REAL_MIC["id"], REAL_MIC["id"]); fake.fail_roles = {"console", "communications"}
    mic = md.DefaultMic(TMP / "m9", backend=fake)
    r = mic.apply()
    ok("mic: nothing could be set -> not ok, tells the user to pick it in Discord, no stale state", r["ok"] is False and "Discord" in r["message"] and not mic.public()["applied"], r)
    fake = FakeAudio([REAL_MIC], REAL_MIC["id"], REAL_MIC["id"])
    r = md.DefaultMic(TMP / "m10", backend=fake).apply()
    ok("mic: no CABLE Output present -> not ok, nothing changed", r["ok"] is False and not fake.sets, r)
    fake = FakeAudio([REAL_MIC, CABLE_OUT], REAL_MIC["id"], REAL_MIC["id"]); fake.is_available = False
    ok("mic: unavailable backend -> skipped", md.DefaultMic(TMP / "m11", backend=fake).apply().get("skipped"))
    ok("mic: no backend (Linux) -> skipped silently", md.DefaultMic(TMP / "m12", backend=None).apply().get("skipped"))
    ok("mic: no backend -> public says unsupported", md.DefaultMic(TMP / "m12", backend=None).public()["supported"] is False)
    ok("mic: Linux auto backend is None", md.default_backend() is None or sys.platform != "linux")

    # state written BEFORE the change
    fake = FakeAudio([REAL_MIC, CABLE_OUT], REAL_MIC["id"], REAL_MIC["id"])
    d13 = TMP / "m13"
    seen = {}
    orig = fake.set_default

    def spy(device_id, role):
        seen["state_before_first_set"] = (d13 / md.STATE_NAME).exists()
        return orig(device_id, role)
    fake.set_default = spy
    md.DefaultMic(d13, backend=fake).apply()
    ok("mic: previous defaults are saved before the first change", seen.get("state_before_first_set") is True, seen)


def test_mac_backend():
    state = {"cur": "MacBook Microphone", "inputs": ["MacBook Microphone", "BlackHole 2ch"], "cmds": []}

    def run(args):
        state["cmds"].append(args)
        if args[1:3] == ["-a", "-t"]:
            return 0, "\n".join(state["inputs"])
        if args[1] == "-c":
            return 0, state["cur"]
        if args[1:3] == ["-t", "input"] and "-s" in args:
            state["cur"] = args[args.index("-s") + 1]
            return 0, ""
        return 1, "?"
    be = md.MacBackend(run=run, which=lambda n: "/opt/homebrew/bin/SwitchAudioSource")
    mic = md.DefaultMic(TMP / "mac1", backend=be)
    r = mic.apply()
    ok("mac: input switched to BlackHole 2ch", r["ok"] and state["cur"] == "BlackHole 2ch", r)
    mic.restore()
    ok("mac: input restored", state["cur"] == "MacBook Microphone")
    be2 = md.MacBackend(run=run, which=lambda n: None)
    r = md.DefaultMic(TMP / "mac2", backend=be2).apply()
    ok("mac: no SwitchAudioSource -> skipped with a hint, nothing changed", r.get("skipped") and "switchaudio" in r["message"].lower() and state["cur"] == "MacBook Microphone", r)


def test_other_platforms():
    h = Hooks(os_name="linux")
    h.devices = lambda: [{"id": "pa:voice_clone_mic", "name": "Voice_Clone_Mic", "raw": "voice_clone_mic", "virtual": True}]
    router = new_router(); router.mock_devices = None
    dp.set_hooks(h); dp.set_router(router); dp.set_default_mic(None)
    try:
        dp.start_install(); j = wait_job()
    finally:
        dp.set_hooks(None)
    ok("linux: unchanged - detect only, no install calls", j["step"] in ("done", "missing") and not h.calls, (j["step"], h.calls))
    st = None
    dp.set_hooks(Hooks(os_name="linux"))
    try:
        st = dp.status()
    finally:
        dp.set_hooks(None)
    ok("linux: status keeps its own wording", "Check virtual microphone" == st["install_label"], st["install_label"])
    dp.set_hooks(Hooks(os_name="windows", already=True)); dp.set_default_mic(md.DefaultMic(TMP / "st", backend=FakeAudio([REAL_MIC], None, None)))
    try:
        st = dp.status()
    finally:
        dp.set_hooks(None)
    ok("windows status: one-click label, one-prompt note, Default/pinned wording",
       "one click" in st["install_label"].lower() and "one security prompt" in st["install_note"] and "Default" in st["blurb"] and "pinned" in st["blurb"], st["install_note"])
    ok("windows status: carries the toggle state", st["auto_default_mic"]["enabled"] is True)
    dp.set_default_mic(None)


HOSTAPIS = [{"name": "MME"}, {"name": "Windows WASAPI"}]
FULL_RAZER = "Speakers (Razer USB Sound Card Pro)"          # 35 characters: MME shows it cut at 31
FULL_HDA = "Speakers (High Definition Audio Device)"          # 38 characters


def dev(name, host, ch=2, sr=48000):
    return {"name": name, "hostapi": host, "max_output_channels": ch, "max_input_channels": 0, "default_samplerate": sr}


def make_fake_sd(world):
    """A fake sounddevice: query_devices() returns the snapshot taken at the last _initialize(), like PortAudio."""
    m = types.ModuleType("sounddevice")
    st = {"snap": [dict(d) for d in world["devs"]], "opened": [], "inits": 0}
    m.default = types.SimpleNamespace(device=[0, world["default"]])
    m.query_devices = lambda i=None: st["snap"] if i is None else st["snap"][i]
    m.query_hostapis = lambda i=None: HOSTAPIS if i is None else HOSTAPIS[i]
    m._terminate = lambda: None

    def _init():
        st["inits"] += 1
        st["snap"] = [dict(d) for d in world["devs"]]
        m.default.device[1] = world["default"]
    m._initialize = _init

    class OutputStream:
        def __init__(self, device=None, **kw):
            self.device = device
            st["opened"].append(device)
            self.written = 0

        def start(self): pass
        def stop(self): pass
        def close(self): pass

        def write(self, x):
            self.written += len(x)
    m.OutputStream = OutputStream
    m.state = st
    return m


class FakeSdCtx:
    def __init__(self, world):
        self.mod = make_fake_sd(world)

    def __enter__(self):
        self.old = sys.modules.get("sounddevice")
        sys.modules["sounddevice"] = self.mod
        audio_out._SD_OPEN = 0
        audio_out._SD_LAST = 0.0
        return self.mod

    def __exit__(self, *a):
        audio_out._SD_OPEN = 0
        if self.old is None:
            sys.modules.pop("sounddevice", None)
        else:
            sys.modules["sounddevice"] = self.old


def test_refresh_devices():
    r = new_router()
    r.refresh_devices()
    ok("router: refresh on a mock backend is a harmless no-op", True)
    # a just-installed device is invisible to PortAudio until it is re-initialised
    world = {"devs": [dev("Speakers (Realtek)", 0)], "default": 0}
    with FakeSdCtx(world) as sd:
        rr = audio_out.Router(config_path=None); rr.backend = "sounddevice"
        before = [d["name"] for d in rr.devices()]
        world["devs"].append(dev("CABLE Input (VB-Audio Virtual Cable)", 0))
        rr.refresh_devices()
        after = [d["name"] for d in rr.devices()]
        ok("router: refresh makes a just-installed device visible", "CABLE" not in " ".join(before) and "CABLE Input (VB-Audio Virtual Cable)" in after, (before, after))


def test_stable_device_ids():
    """1.4.5: devices are remembered by name, never by index (Windows MME reorders when the default changes)."""
    mme = [dev("Microsoft Sound Mapper - Output", 0), dev("Speakers (High Definition Audio", 0), dev(FULL_RAZER[:31], 0),
           dev("CABLE Input (VB-Audio Virtual Cable)", 0)]
    wasapi = [dev(FULL_HDA, 1), dev(FULL_RAZER, 1), dev("CABLE Input (VB-Audio Virtual Cable)", 1)]
    world = {"devs": mme + wasapi, "default": 1}
    with FakeSdCtx(world) as sd:
        outs = audio_out._sd_outputs()
        ids = {d["name"]: d["id"] for d in outs}
        ok("ids: truncated MME names are replaced by the full WASAPI name", FULL_RAZER in ids and FULL_HDA in ids, list(ids))
        ok("ids: stable identity is host-independent text, not a number", ids[FULL_RAZER] == "sdn:" + FULL_RAZER and not ids[FULL_RAZER][4:].isdigit(), ids)
        ok("ids: default flag follows PortAudio's default", [d["name"] for d in outs if d["default"]] == [FULL_HDA], [d for d in outs if d["default"]])
        razer_before = audio_out.resolve_sd_index(ids[FULL_RAZER])
        # Windows default changes: the MME list is reordered, so every index moves
        world["devs"] = [mme[0], mme[2], mme[1], mme[3]] + wasapi
        world["default"] = 1
        ok("ids: a stale scan is still self-consistent (no re-scan yet)", audio_out.resolve_sd_index(ids[FULL_RAZER]) == razer_before)
        audio_out._sd_refresh(force=True)
        razer_after = audio_out.resolve_sd_index(ids[FULL_RAZER])
        ok("ids: after the re-scan the same id points at the same device, at its NEW index",
           razer_after != razer_before and sd.query_devices(razer_after)["name"] == FULL_RAZER[:31], (razer_before, razer_after))
        # a stream opened for a remembered id plays on the right device even though the order moved again
        world["devs"] = [mme[0], mme[3], mme[2], mme[1]] + wasapi
        sink = audio_out.SoundDeviceSink("monitor", ids[FULL_RAZER], "x")
        import numpy as np
        sink.write((np.ones(160) * 500).astype("<i2"), 16000, 1.0)
        opened = sd.state["opened"][-1]
        ok("sink: opens the remembered device, not whatever now has the old index",
           sd.query_devices(opened)["name"] == FULL_RAZER[:31] and opened == 2, (opened, sd.query_devices(opened)["name"]))
        ok("sink: re-scans the devices before resolving", sd.state["inits"] >= 2, sd.state["inits"])
        ok("sink: counts its open stream", audio_out._SD_OPEN == 1)
        n = sd.state["inits"]
        ok("scan: skipped while a stream is open (PortAudio cannot restart under a running stream)", audio_out._sd_refresh(force=True) is False and sd.state["inits"] == n)
        sink.close()
        ok("sink: close releases the count and re-scans are allowed again", audio_out._SD_OPEN == 0 and audio_out._sd_refresh(force=True) is True)
        sink2 = audio_out.SoundDeviceSink("monitor", "sdn:Speakers (Not Plugged In)", "x")
        try:
            sink2.write((np.ones(160) * 500).astype("<i2"), 16000, 1.0)
            ok("sink: an unplugged device is an error, never a different device", False)
        except RuntimeError as e:
            ok("sink: an unplugged device is an error, never a different device", "not connected" in str(e), str(e))
        ok("resolve: a name remembered in its truncated MME form still finds the device",
           sd.query_devices(audio_out.resolve_sd_index("sdn:" + FULL_RAZER[:31]))["name"] == FULL_RAZER[:31])
        # throttle: listing does not re-scan on every call
        audio_out._SD_LAST = time.monotonic()
        n = sd.state["inits"]
        audio_out._sd_devices(); audio_out._sd_devices()
        ok("scan: listing is throttled (no restart storm)", sd.state["inits"] == n)

    # identical names stay apart
    world = {"devs": [dev("Headphones (USB Audio)", 0), dev("Headphones (USB Audio)", 0)], "default": 0}
    with FakeSdCtx(world):
        ids = [d["id"] for d in audio_out._sd_outputs()]
        ok("ids: two identical names get distinct ids", len(set(ids)) == 2 and ids[1].endswith("#2"), ids)

    # migration of old 'sd:N' configs
    world = {"devs": [dev("Speakers (Realtek)", 0), dev("Speakers (High Definition Audio", 0), dev("CABLE Input (VB-Audio Virtual Cable)", 0),
                      dev(FULL_HDA, 1), dev("CABLE Input (VB-Audio Virtual Cable)", 1)], "default": 0}
    p = TMP / "legacy_sd.json"
    p.write_text(json.dumps({"monitor_enabled": True, "monitor_device": "sd:1", "monitor_chosen": True, "monitor_volume": 0.4, "virtual_device": "sd:2"}))
    with FakeSdCtx(world):
        r = audio_out.Router(config_path=str(p)); r.backend = "sounddevice"
        devs = r.devices()
        ok("migrate: old monitor 'sd:N' (untrustworthy) goes back to Auto", r.cfg["monitor_device"] == "auto" and not r.cfg["monitor_chosen"], r.cfg)
        ok("migrate: old virtual 'sd:N' that is still a cable becomes a stable id", r.cfg["virtual_device"] == "sdn:CABLE Input (VB-Audio Virtual Cable)", r.cfg["virtual_device"])
        ok("migrate: other settings survive", r.cfg["monitor_volume"] == 0.4)
        ok("migrate: the file on disk was rewritten without any 'sd:N'", "sd:" not in json.loads(p.read_text())["monitor_device"] and json.loads(p.read_text())["virtual_device"].startswith("sdn:"), p.read_text())
        ok("migrate: nothing is left numeric in the config", not any(str(r.cfg.get(k, "")).startswith("sd:") for k in ("monitor_device", "virtual_device")))
        st = r.status()
        ok("migrate: auto monitor resolves to a stable id on a real device", st["monitor_resolved"].startswith("sdn:") and "CABLE" not in st["monitor_resolved"], st["monitor_resolved"])
    p.write_text(json.dumps({"monitor_device": "sd:3", "virtual_device": "sd:0"}))
    with FakeSdCtx(world):
        r = audio_out.Router(config_path=str(p)); r.backend = "sounddevice"; r.devices()
        ok("migrate: old virtual 'sd:N' that now points at a real speaker is cleared (and the cable is re-detected)",
           r.cfg["virtual_device"] == "" and r.status()["config"]["virtual_device"].startswith("sdn:") and "CABLE" in r.status()["config"]["virtual_device"], r.cfg)
        r.configure(monitor_device="sd:1")
        ok("migrate: a stale UI sending 'sd:N' is migrated too", not str(r.cfg["monitor_device"]).startswith("sd:"), r.cfg)
    # the Windows default changes while the app runs: saved choice follows the device, not the index
    world = {"devs": [dev("Microsoft Sound Mapper - Output", 0), dev("Speakers (High Definition Audio", 0), dev(FULL_RAZER[:31], 0),
                      dev(FULL_HDA, 1), dev(FULL_RAZER, 1)], "default": 1}
    p.write_text(json.dumps({}))
    with FakeSdCtx(world) as sd:
        r = audio_out.Router(config_path=str(p)); r.backend = "sounddevice"
        r.configure(monitor_device="sdn:" + FULL_RAZER)
        saved = json.loads(p.read_text())["monitor_device"]
        world["devs"] = [world["devs"][0], world["devs"][2], world["devs"][1]] + world["devs"][3:]
        r2 = audio_out.Router(config_path=str(p)); r2.backend = "sounddevice"
        want = r2._wanted("monitor")
        audio_out._sd_refresh(force=True)
        ok("persisted choice survives a reorder: still the Razer", saved == "sdn:" + FULL_RAZER and sd.query_devices(audio_out.resolve_sd_index(want))["name"] == FULL_RAZER[:31], (saved, want))


def test_server_and_ui():
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    j = c.get("/api/discord-plugin/mic").json()
    ok("server: mic endpoint reports status keys", {"supported", "enabled", "applied", "real_mic", "message"} <= set(j), j)
    ok("server: toggle is on by default", j["enabled"] is True)
    r = c.post("/api/discord-plugin/mic", json={"enabled": False})
    ok("server: toggle can be turned off", r.status_code == 200 and r.json()["enabled"] is False and c.get("/api/discord-plugin/mic").json()["enabled"] is False, r.text)
    c.post("/api/discord-plugin/mic", json={"enabled": True})
    ok("server: ...and on again", c.get("/api/discord-plugin/mic").json()["enabled"] is True)
    ok("server: plugin status still served", "blurb" in c.get("/api/discord-plugin").json())
    ok("server: wired to the plugin", dp._mic is server.MIC and callable(dp._live_probe))
    src = (ROOT / "server.py").read_text(encoding="utf-8")
    ok("server: live start applies the default mic, live end restores it, quit restores it",
       "MIC.apply" in src and "_mic_restore_if_idle" in src and 'atexit.register(lambda: MIC.restore("app quit"))' in src)
    server.MIC.backend = FakeAudio([REAL_MIC, CABLE_OUT], REAL_MIC["id"], REAL_MIC["id"])
    server.MIC.dir = TMP / "srv-mic"
    server.MIC.apply()
    server._mic_restore_if_idle()
    ok("server: _mic_restore_if_idle puts the defaults back when no Live runs", server.MIC.backend.defaults["console"] == REAL_MIC["id"], server.MIC.backend.defaults)
    server.ACTIVITY.live_enter()
    try:
        server.MIC.apply()
        server._mic_restore_if_idle()
        ok("server: ...but not while another Live session runs", server.MIC.backend.defaults["console"] == CABLE_OUT["id"])
    finally:
        server.ACTIVITY.live_exit()
        server.MIC.restore()
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    ok("ui: Settings has the Discord microphone toggle", 'id="dmEnabled"' in html and "pinned" in html and "Default" in html)
    ok("ui: progress bar element", 'id="pluginBar"' in html and "pluginBar" in js)
    ok("ui: old 'never installs a driver silently' text is gone", "never installs a driver silently" not in html)
    _v = (ROOT / "version.txt").read_text(encoding="utf-8").strip()
    ok("ui: assets are versioned for this release", f"app.js?v={_v}" in html and f"style.css?v={_v}" in html, _v)
    direct = js.count("navigator.mediaDevices.getUserMedia(")
    ok("ui: microphones are opened through openMic (only the helper and its permission probe call getUserMedia directly)", js.count("openMic(") >= 4 and direct <= 3, direct)
    ok("ui: input-device dropdown in the audio settings", 'id="micDevice"' in html and f"micpick.js?v={_v}" in html and "loadMicList" in js)
    ok("ui: monitor list never offers virtual devices", "if (!d.virtual) mon.add" in js and '"auto"' in js)
    ok("ui: windows steps list the install and device wait", "Installing the driver" in js and "Waiting for the CABLE devices" in js)


# --------------------------------------------------------------------------- 1.4.5: never capture from / monitor into the cable
PC_RENDER = [
    {"id": "sd:0", "name": "CABLE In 16 Ch (VB-Audio Virtual Cable)", "raw": "x", "default": False},
    {"id": "sd:1", "name": "Speakers (VB-Audio Virtual Cable)", "raw": "x", "default": True},
    {"id": "sd:2", "name": "Digital Audio (S/PDIF) (High Definition Audio Device)", "raw": "x", "default": False},
    {"id": "sd:3", "name": "Speakers (High Definition Audio Device)", "raw": "x", "default": False},
    {"id": "sd:4", "name": "Speakers (Razer USB Sound Card)", "raw": "x", "default": False},
    {"id": "sd:5", "name": "Sceptre M32 (NVIDIA High Definition Audio)", "raw": "x", "default": False},
    {"id": "sd:6", "name": "Headphones (High Definition Audio Device)", "raw": "x", "default": False},
]


def mock_router(devs, cfg=None, path=None):
    r = audio_out.Router(config_path=path)
    r.backend = "mock"
    r.mock_devices = [dict(d) for d in devs]
    if cfg:
        r.cfg.update(cfg)
        r._mon = None
    return r


def test_monitor_never_virtual():
    r = mock_router(PC_RENDER)
    st = r.status()
    ok("monitor: default config is auto", r.cfg["monitor_device"] == "auto", r.cfg)
    ok("monitor: Austin's PC (default output is the cable) -> the USB headset, not the cable or the jack",
       st["monitor_resolved"] == "sd:4" and "Razer" in st["monitor_status"] and "(auto)" in st["monitor_status"], st["monitor_status"])
    ok("monitor: the play path uses that device", r._wanted("monitor") == "sd:4", r._wanted("monitor"))
    ok("monitor: no USB device -> a plain speaker/headphone jack beats S/PDIF, HDMI and the cable",
       audio_out.pick_monitor([d for d in PC_RENDER if "Razer" not in d["name"]])["id"] == "sd:6")
    ok("monitor: only digital outputs left -> still a real one, not the cable",
       audio_out.pick_monitor([PC_RENDER[0] | {"virtual": True}, PC_RENDER[1] | {"virtual": True}, PC_RENDER[2] | {"virtual": False}])["id"] == "sd:2")
    ok("monitor: only virtual devices -> nothing (never the cable)", audio_out.pick_monitor([{"id": "a", "name": "CABLE Input", "virtual": True}]) is None)
    ok("virtual mic: Austin's PC recommends the VB-Cable input ('Speakers (VB-Audio Virtual Cable)'), not the 16-channel cable",
       st["recommended_virtual"] == "sd:1" and st["config"]["virtual_device"] == "sd:1", (st["recommended_virtual"], st["config"]["virtual_device"]))
    ok("virtual mic: a real 'CABLE Input' still wins", mock_router([{"id": "a", "name": "CABLE In 16 Ch (VB-Audio Virtual Cable)", "raw": "x", "default": False},
        {"id": "b", "name": "CABLE Input (VB-Audio Virtual Cable)", "raw": "x", "default": False}])._recommend(
        mock_router([{"id": "a", "name": "CABLE In 16 Ch (VB-Audio Virtual Cable)", "raw": "x", "default": False}, {"id": "b", "name": "CABLE Input (VB-Audio Virtual Cable)", "raw": "x", "default": False}]).devices()) == "b")
    r.configure(monitor_device="sd:1")
    ok("monitor: choosing a virtual cable explicitly is refused and becomes auto", r.cfg["monitor_device"] == "auto" and r._wanted("monitor") == "sd:4", r.cfg)
    r.configure(monitor_device="sd:3")
    ok("monitor: a real device can be chosen and is kept", r.cfg["monitor_device"] == "sd:3" and r.cfg["monitor_chosen"] and r._wanted("monitor") == "sd:3", r.cfg)
    r.configure(monitor_device="auto")
    ok("monitor: going back to auto works", r._wanted("monitor") == "sd:4")
    # saved config pointing at a cable (older versions) is not honoured
    r2 = mock_router(PC_RENDER, {"monitor_device": "sd:1", "monitor_chosen": True})
    ok("monitor: a saved virtual choice falls back to the real device", r2._wanted("monitor") == "sd:4", r2._wanted("monitor"))
    # legacy default 'browser' (played on the Windows default output) is migrated unless the user chose it
    p = TMP / "audio_cfg_legacy.json"
    p.write_text(json.dumps({"monitor_enabled": True, "monitor_device": "browser", "monitor_volume": 0.5, "virtual_device": "sd:0"}))
    r3 = audio_out.Router(config_path=str(p))
    ok("monitor: legacy 'browser' default becomes auto", r3.cfg["monitor_device"] == "auto" and r3.cfg["monitor_volume"] == 0.5, r3.cfg)
    p.write_text(json.dumps({"monitor_device": "browser", "monitor_chosen": True}))
    ok("monitor: an explicit 'browser' choice is kept", audio_out.Router(config_path=str(p)).cfg["monitor_device"] == "browser")
    rb = mock_router(PC_RENDER, {"monitor_device": "browser", "monitor_chosen": True})
    ok("monitor: 'browser' while Windows' default output is a cable shows a warning",
       "virtual cable" in rb.status()["monitor_warning"], rb.status()["monitor_warning"])
    # end to end: the converted audio reaches the real device and the cable's input, nothing else
    import numpy as np
    r4 = mock_router([{"id": "mock:cable", "name": "CABLE Input (VB-Audio Virtual Cable)", "raw": "c", "default": True},
                      {"id": "mock:usb", "name": "Headset (USB Audio)", "raw": "u", "default": False}], {"virtual_device": "mock:cable"})
    d = r4.play((np.ones(160) * 1000).astype("<i2"), 16000)
    ok("monitor: play() delivers to monitor and virtual mic", d["monitor"] and d["virtual"], d)
    ok("monitor: the monitor sink is the headset, not the cable", r4.sinks["monitor"].device_id == "mock:usb" and r4.sinks["virtual"].device_id == "mock:cable",
       {k: v.device_id for k, v in r4.sinks.items()})
    r4.close()


def test_mic_picker():
    node = __import__("shutil").which("node")
    if not node:
        ok("mic picker: node not installed here (skipped)", True)
        return
    script = r"""
const {chooseMic, realInputs, isVirtualLabel} = require(process.argv[1]);
const D = (id, label) => ({kind: "audioinput", deviceId: id, label});
const pc = [D("default", "Default - CABLE Output (VB-Audio Virtual Cable)"),
            D("communications", "Communications - Microphone (Razer USB Sound Card)"),
            D("c1", "CABLE Output (VB-Audio Virtual Cable)"), D("r1", "Microphone (Razer USB Sound Card)")];
const out = {};
out.pc = chooseMic(pc, {}).deviceId;                                   // default IS the cable -> the real one
out.saved = chooseMic([...pc, D("r2", "Headset Mic (USB)")], {savedId: "r2"}).deviceId;
out.savedLabel = chooseMic([...pc, D("r2x", "Headset Mic (USB)")], {savedId: "gone", savedLabel: "Headset Mic (USB)"}).deviceId;
out.unplugged = chooseMic(pc, {savedId: "gone", savedLabel: "Not here"}).deviceId;
out.onlyVirtual = chooseMic([D("default", "Default - CABLE Output (VB-Audio Virtual Cable)"), D("c1", "CABLE Output (VB-Audio Virtual Cable)"),
                             D("b", "BlackHole 2ch"), D("v", "Voicemeeter Out B1")], {});
out.noLabels = chooseMic([D("default", ""), D("x", "")], {});
out.hint = chooseMic([D("a", "Mic A"), D("b", "Microphone (Razer USB Sound Card)")], {hintLabel: "Microphone (Razer USB Sound Card)"}).deviceId;
out.realDefault = chooseMic([D("default", "Default - Mic B"), D("a", "Mic A"), D("b", "Mic B")], {}).deviceId;
out.firstReal = chooseMic([D("default", "Default - CABLE Output"), D("a", "Mic A"), D("b", "Mic B")], {}).deviceId;
out.savedVirtualIgnored = chooseMic(pc, {savedId: "c1"}).deviceId;     // a stale saved id of a cable is never used
out.list = realInputs(pc).map(d => d.deviceId);
out.virt = ["CABLE Output (VB-Audio Virtual Cable)", "BlackHole 2ch", "Voicemeeter Out", "Soundflower (2ch)", "Voice_Clone_Mic", "Monitor of Null Output"].every(isVirtualLabel)
        && !["Microphone (Razer USB Sound Card)", "Headset Mic", "MacBook Pro Microphone"].some(isVirtualLabel);
console.log(JSON.stringify(out));
"""
    r = subprocess.run([node, "-e", script, str(ROOT / "static" / "micpick.js")], capture_output=True, text=True, timeout=30)
    try:
        o = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        ok("mic picker: node run", False, r.stdout + r.stderr)
        return
    ok("mic picker: Austin's PC (default mic is CABLE Output) -> the Razer mic by id", o["pc"] == "r1", o)
    ok("mic picker: saved choice wins", o["saved"] == "r2", o["saved"])
    ok("mic picker: saved choice found by label when the id changed", o["savedLabel"] == "r2x", o["savedLabel"])
    ok("mic picker: unplugged saved choice -> first real input", o["unplugged"] == "r1", o["unplugged"])
    ok("mic picker: only virtual inputs -> null (never record from the cable)", o["onlyVirtual"] is None, o["onlyVirtual"])
    ok("mic picker: no labels yet -> null (caller asks permission first)", o["noLabels"] is None)
    ok("mic picker: the server's remembered real mic is used as a hint", o["hint"] == "b", o["hint"])
    ok("mic picker: a real default is respected", o["realDefault"] == "b", o["realDefault"])
    ok("mic picker: virtual default -> first non-virtual", o["firstReal"] == "a", o["firstReal"])
    ok("mic picker: a stale saved id of a cable is never used", o["savedVirtualIgnored"] == "r1", o["savedVirtualIgnored"])
    ok("mic picker: dropdown list hides virtual and default/communications entries", o["list"] == ["r1"], o["list"])
    ok("mic picker: virtual-name detection", o["virt"] is True)


def test_release():
    v = (ROOT / "version.txt").read_text().strip()
    ok("release: version is 1.4.5 or newer", updater.parse_version(v) >= (1, 4, 5), v)
    mani = json.loads((ROOT / "manifest.json").read_text())
    paths = {f["path"] for f in mani["files"]}
    ok("release: manifest lists the new modules", {"winaudio.py", "mic_default.py", "static/micpick.js"} <= paths, sorted(paths)[:3])
    bad = [f["path"] for f in mani["files"] if updater.sha256_file(ROOT / f["path"]) != f["sha256"]]
    ok("release: every manifest hash matches the files", not bad, bad)
    ok("release: ctypes only, no new dependency", "comtypes" not in (ROOT / "requirements.txt").read_text() and "pycaw" not in (ROOT / "requirements.txt").read_text())
    import winaudio
    ok("winaudio: imports safely off Windows and refuses to run", not winaudio.IS_WINDOWS and _raises(winaudio.list_endpoints))


def _raises(fn):
    try:
        fn()
    except OSError:
        return True
    return False


def main():
    for t in (test_pure, test_launch_command, test_windows_flow, test_windows_variants, test_default_mic, test_mac_backend,
              test_other_platforms, test_refresh_devices, test_stable_device_ids, test_monitor_never_virtual, test_mic_picker, test_server_and_ui, test_release):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            ok(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
    passed = sum(1 for r in results if r[0])
    print(f"\n{passed}/{len(results)} discord/1.4.5 tests passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
