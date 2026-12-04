"""Tests for 1.4.3: Export / Import voice (.pvoice), sync folder, global hotkey + live effect switch, themes,
Clean Uninstall (dry runs and temp folders only) and AMD GPU classification. Runs on Linux without a GPU."""
from __future__ import annotations

import io
import json
import os
import random
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_training as TT  # noqa: E402  (sets VCS_DATA / VCS_SKIP_UPDATE, gives ok() and audio helpers)

import library as library_mod  # noqa: E402
import portability as pv  # noqa: E402
import hotkey as hk  # noqa: E402
import windowframe  # noqa: E402
import uninstall as un  # noqa: E402
import amd_gpu  # noqa: E402
import updater  # noqa: E402
import bugreport  # noqa: E402

ok, results = TT.ok, TT.results
TMP = Path(tempfile.mkdtemp(prefix="pv-port-test-"))


def make_data(name: str, vid="a1b2c3d4e5f6", vname="Joshua Graham", trained=True, clips=2):
    data = TMP / name / "data"
    TT.make_voice(data / "voices", vid, 12.0)
    m = json.loads((data / "voices" / vid / "meta.json").read_text())
    m["name"] = vname
    (data / "voices" / vid / "meta.json").write_text(json.dumps(m))
    lib = library_mod.Library(data)
    src = None
    for i in range(clips):
        it, _ = lib.add_file(TT.wav(TMP / name / f"c{i}.wav", TT.speech(4.0 + i, f=140 + 20 * i)), voice=vid, voice_name=vname,
                             role="source" if i == 0 else "clip", kind="upload", original=f"clip{i}.wav", name=f"clip{i}.wav")
        src = src or it
    if src:
        m["source_item"] = src["id"]; m["source_window"] = {"start": 0, "end": 4}
        (data / "voices" / vid / "meta.json").write_text(json.dumps(m))
    if trained:
        md = data / "models" / "finetuned" / vid
        md.mkdir(parents=True)
        (md / "model.pth").write_bytes(os.urandom(4096))
        (md / "model.json").write_text(json.dumps({"use": True, "steps": 600, "seconds": 180.0, "commit": "abc"}))
    # a prepared reference cache, like the real app leaves behind
    import refprep
    refprep.prepared_ref(data / "voices" / vid / "ref.wav")
    return data, lib, vid


def voices_of(data: Path):
    out = []
    if not (data / "voices").is_dir():
        return out
    for p in sorted((data / "voices").iterdir()):
        if p.is_dir() and (p / "meta.json").exists():
            out.append(json.loads((p / "meta.json").read_text()))
    return out


# ------------------------------------------------------------------ export / import
def test_roundtrip():
    a, liba, vid = make_data("rt-a")
    out = TMP / "rt-out" / pv.bundle_filename("Joshua Graham", vid)
    res = pv.export_voice(a, vid, out, "1.4.3", library=liba)
    ok("export: writes the .pvoice file", out.is_file() and res["bytes"] > 0, res)
    ok("export: no leftover .part file", not list(out.parent.glob("*.part")))
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        man = json.loads(z.read("manifest.json"))
        blob = b"".join(z.read(n) for n in names)
    ok("export: manifest has format, version, app version, voice", man["format"] == pv.FORMAT and man["format_version"] == 1 and man["app_version"] == "1.4.3" and man["voice"]["id"] == vid, {k: man[k] for k in ("format", "format_version", "voice")})
    ok("export: includes sample, prepared ref, model, library and settings",
       {"voice/ref.wav", "voice/ref_prepared.wav", "voice/meta.json", "model/model.pth", "model/model.json", "library/items.json"} <= set(names), names)
    ok("export: 2 library clips inside", sum(1 for n in names if n.startswith("library/") and n.endswith(".wav")) == 2)
    ok("export: every path is relative and safe", all(pv.safe_member(n) for n in names), names)
    ok("export: no absolute machine paths inside", str(a).encode() not in blob and str(TMP).encode() not in blob)
    ok("export: manifest lists every file with sha256", {f["path"] for f in man["files"]} == set(names) - {"manifest.json"} and all(len(f["sha256"]) == 64 for f in man["files"]))
    # import on a "second computer"
    b = TMP / "rt-b" / "data"; b.mkdir(parents=True)
    libb = library_mod.Library(b)
    r = pv.import_voice(out, b, library=libb, existing=[])
    ok("import: imported", r["status"] == "imported" and r["trained"] and r["library_items"] == 2, {k: r.get(k) for k in ("status", "trained", "library_items")})
    nv = r["voice"]["id"]
    ok("import: keeps the voice id and name", nv == vid and r["voice"]["name"] == "Joshua Graham")
    ok("import: sample and model in the right folders", (b / "voices" / vid / "ref.wav").is_file() and (b / "models" / "finetuned" / vid / "model.pth").is_file())
    ok("import: model bytes identical", (b / "models" / "finetuned" / vid / "model.pth").read_bytes() == (a / "models" / "finetuned" / vid / "model.pth").read_bytes())
    items = libb.items(voice=vid)
    ok("import: library re-indexed under the voice", len([i for i in items if not i.get("external")]) == 2 and all(libb.abs_path(i).is_file() for i in items), [i["file"] for i in items])
    m = json.loads((b / "voices" / vid / "meta.json").read_text())
    ok("import: source_item still points at its library item", m.get("source_item") in {i["id"] for i in items})
    ok("import: records where it came from", m.get("imported", {}).get("original_id") == vid and m.get("sync", {}).get("fingerprint") == man["fingerprint"])
    import refprep
    pj = json.loads((b / "voices" / vid / "ref_prepared.json").read_text())
    st = (b / "voices" / vid / "ref.wav").stat()
    ok("import: prepared-reference cache re-keyed to the new file (no rebuild needed)", pj["size"] == st.st_size and pj["mtime"] == int(st.st_mtime))
    ok("import: prepared reference is reused", refprep.prepared_ref(b / "voices" / vid / "ref.wav").name == "ref_prepared.wav")
    ok("import: no staging folder left", not list((b / "tmp").glob("import-*")))
    ok("import: fingerprint identical on both computers", pv.local_state(b, vid, libb)["fingerprint"] == man["fingerprint"] == pv.local_state(a, vid, liba)["fingerprint"])
    return out, a, liba, vid


def corrupt_copy(src: Path, dest: Path, mutate) -> Path:
    with zipfile.ZipFile(src) as z, zipfile.ZipFile(dest, "w") as o:
        for i in z.infolist():
            data = z.read(i)
            name, data = mutate(i.filename, data)
            if name is not None:
                o.writestr(name, data)
    return dest


def test_validation(bundle: Path):
    def flip(name, data):
        if name == "model/model.pth":
            data = bytes([data[0] ^ 0xFF]) + data[1:]
        return name, data
    bad = corrupt_copy(bundle, TMP / "bad-hash.pvoice", flip)
    try:
        pv.validate(bad); ok("validate: changed file -> checksum error", False)
    except pv.BundleError as e:
        ok("validate: changed file -> checksum error", "checksum" in str(e), e)
    d = TMP / "vh" / "data"; d.mkdir(parents=True)
    try:
        pv.import_voice(bad, d, library=library_mod.Library(d)); ok("import: refuses a damaged file", False)
    except pv.BundleError:
        ok("import: refuses a damaged file and writes nothing", not (d / "voices").exists() or not any((d / "voices").iterdir()))
    # traversal: add an extra entry with ../ (and list it in the manifest so only the path check can stop it)
    for evil in ("../evil.txt", "voice/../../evil.txt", "/etc/evil", "C:/Windows/evil", "voice\\..\\evil", "other/evil.txt"):
        def add_evil(name, data, evil=evil):
            if name == "manifest.json":
                m = json.loads(data); m["files"].append({"path": evil, "sha256": "0" * 64, "size": 1}); data = json.dumps(m).encode()
            return name, data
        p = corrupt_copy(bundle, TMP / "evil.pvoice", add_evil)
        with zipfile.ZipFile(p, "a") as z:
            zi = zipfile.ZipInfo(evil); z.writestr(zi, b"x")
        try:
            pv.validate(p); ok(f"validate: rejects traversal path {evil!r}", False)
        except pv.BundleError as e:
            ok(f"validate: rejects traversal path {evil!r}", "unsafe" in str(e).lower(), e)
    ok("validate: nothing escaped to the temp root", not (TMP / "evil.txt").exists() and not (TMP.parent / "evil.txt").exists())
    # unlisted extra file
    p = corrupt_copy(bundle, TMP / "extra.pvoice", lambda n, d: (n, d))
    with zipfile.ZipFile(p, "a") as z:
        z.writestr("voice/extra.wav", b"RIFF")
    try:
        pv.validate(p); ok("validate: rejects files not in the manifest", False)
    except pv.BundleError as e:
        ok("validate: rejects files not in the manifest", "not in its manifest" in str(e), e)
    # newer format
    def newer(name, data):
        if name == "manifest.json":
            m = json.loads(data); m["format_version"] = 99; data = json.dumps(m).encode()
        return name, data
    try:
        pv.validate(corrupt_copy(bundle, TMP / "newer.pvoice", newer)); ok("validate: newer format -> update the app", False)
    except pv.BundleError as e:
        ok("validate: newer format -> update the app", "newer" in str(e), e)
    # size limit
    def huge(name, data):
        if name == "manifest.json":
            m = json.loads(data); m["files"][0]["size"] = pv.MAX_MEMBER_BYTES + 1; data = json.dumps(m).encode()
        return name, data
    try:
        pv.validate(corrupt_copy(bundle, TMP / "huge.pvoice", huge)); ok("validate: size limit", False)
    except pv.BundleError as e:
        ok("validate: size limit", "too large" in str(e), e)
    # not a zip / no manifest
    (TMP / "junk.pvoice").write_bytes(b"hello")
    try:
        pv.validate(TMP / "junk.pvoice"); ok("validate: junk file", False)
    except pv.BundleError:
        ok("validate: junk file", True)
    try:
        pv.validate(corrupt_copy(bundle, TMP / "noman.pvoice", lambda n, d: (None if n == "manifest.json" else n, d))); ok("validate: no manifest", False)
    except pv.BundleError as e:
        ok("validate: no manifest", "manifest" in str(e).lower() or "unsafe" in str(e).lower(), e)
    ok("safe_member: accepts normal paths", pv.safe_member("library/abc123def0.wav") == "library/abc123def0.wav" and pv.safe_member("training/clips/a b.wav"))
    ok("safe_member: rejects dot files and deep paths", pv.safe_member("voice/.hidden") is None and pv.safe_member("voice/a/b/c.wav") is None)


def test_clash(bundle: Path, vid: str):
    d, lib, _ = make_data("clash", vid=vid, vname="Joshua Graham", trained=False, clips=1)
    existing = voices_of(d)
    r = pv.import_voice(bundle, d, library=lib, existing=existing)
    ok("clash: same voice -> asks, writes nothing", r["status"] == "clash" and r["clash"]["kind"] == "same_voice" and len(voices_of(d)) == 1, r.get("clash"))
    r = pv.import_voice(bundle, d, library=lib, existing=existing, on_clash="rename")
    ok("clash: keep both -> new id and free name", r["status"] == "imported" and r["voice"]["id"] != vid and r["voice"]["name"] == "Joshua Graham (2)" and len(voices_of(d)) == 2, r["voice"]["name"])
    removed = []

    def remove(v):
        removed.append(v)
        import shutil
        shutil.rmtree(d / "voices" / v)
    r = pv.import_voice(bundle, d, library=lib, existing=voices_of(d), on_clash="overwrite", remove_voice=remove)
    ok("clash: replace -> old voice set aside, bundle's voice in place", r["status"] == "imported" and removed == [vid] and r["voice"]["id"] == vid
       and (d / "models" / "finetuned" / vid / "model.pth").is_file(), removed)
    # same name, different voice
    d2, lib2, _ = make_data("clash2", vid="ffffffffffff", vname="joshua graham", trained=False, clips=0)
    r = pv.import_voice(bundle, d2, library=lib2, existing=voices_of(d2))
    ok("clash: same name (case-insensitive) -> asks", r["status"] == "clash" and r["clash"]["kind"] == "same_name")
    ok("unique_name: counts up", pv.unique_name("A", [{"name": "A"}, {"name": "A (2)"}]) == "A (3)")


def test_sync(bundle: Path, a: Path, liba, vid: str):
    sync = TMP / "OneDrive" / "Phantom Voices"; sync.mkdir(parents=True)
    d = TMP / "sync-b" / "data"; d.mkdir(parents=True)
    libd = library_mod.Library(d)
    try:
        pv.check_sync_folder(str(d / "voices"), d); ok("sync: refuses a folder inside the data folder", False)
    except ValueError:
        ok("sync: refuses a folder inside the data folder", True)
    try:
        pv.check_sync_folder(str(d.parent), d); ok("sync: refuses a folder that contains the data folder", False)
    except ValueError:
        ok("sync: refuses a folder that contains the data folder", True)
    try:
        pv.check_sync_folder("relative/path", d); ok("sync: refuses relative paths", False)
    except ValueError:
        ok("sync: refuses relative paths", True)
    s = pv.save_sync(d, {"folder": str(sync)})
    ok("sync: settings saved", pv.load_sync(d)["folder"] == str(sync) and s["auto_scan"])
    # computer A exports to the sync folder
    res = pv.export_voice(a, vid, sync / pv.bundle_filename("Joshua Graham", vid), "1.4.3", library=liba)
    (sync / "notes.txt").write_text("not a voice")
    (sync / "broken.pvoice").write_bytes(b"PK\x03\x04garbage")
    sc = pv.SyncScanner()
    r = sc.scan(str(sync), d, voices_of(d), libd)
    st = {i["file"]: i["status"] for i in r["items"]}
    ok("sync scan: new voice is available to import", st.get(res["name"]) == "new" and r["available"] == 1, st)
    ok("sync scan: broken file listed as invalid, other files ignored", st.get("broken.pvoice") == "invalid" and "notes.txt" not in st)
    t0 = time.time()
    for _ in range(20):
        sc.scan(str(sync), d, voices_of(d), libd)
    ok("sync scan: cheap when nothing changed (cached manifests)", time.time() - t0 < 2.0, f"{time.time() - t0:.2f}s for 20 scans")
    pv.import_voice(sync / res["name"], d, library=libd, existing=voices_of(d))
    r = sc.scan(str(sync), d, voices_of(d), libd)
    st = {i["file"]: i["status"] for i in r["items"]}
    ok("sync scan: after import it is up to date", st.get(res["name"]) == "same" and r["available"] == 0, st)
    # A re-exports after a change (renamed model json -> different fingerprint), later in time
    mj = a / "models" / "finetuned" / vid / "model.json"
    j = json.loads(mj.read_text()); j["steps"] = 1000; mj.write_text(json.dumps(j))
    time.sleep(1.1)
    pv.export_voice(a, vid, sync / res["name"], "1.4.3", library=liba)
    r = sc.scan(str(sync), d, voices_of(d), libd)
    st = {i["file"]: i["status"] for i in r["items"]}
    ok("sync scan: a newer export is offered again", st.get(res["name"]) == "newer", st)
    # our own export is not offered back to us
    r2 = sc.scan(str(sync), a, voices_of(a), liba)
    ok("sync scan: computer A doesn't see its own export as new", {i["file"]: i["status"] for i in r2["items"]}.get(res["name"]) == "same")
    ok("sync scan: missing folder -> error, no crash", sc.scan(str(TMP / "nope"), d, [], libd)["error"])
    # atomic write: a failing export leaves the old file untouched
    before = (sync / res["name"]).read_bytes()
    try:
        pv.export_voice(a, "000000000000", sync / res["name"], "1.4.3", library=liba)
    except pv.BundleError:
        pass
    ok("sync: failed export leaves the previous file intact", (sync / res["name"]).read_bytes() == before and not list(sync.glob("*.part")))


def test_server_portability():
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    vid = "0123456789ab"
    TT.make_voice(server.VOICES, vid, 10.0)
    ex = TMP / "srv-exports"; ex.mkdir()
    r = c.post(f"/api/voices/{vid}/bundle", json={"target": "folder", "folder": str(ex)})
    ok("server: export voice", r.status_code == 200 and Path(r.json()["path"]).is_file(), r.text[:200])
    name = r.json()["name"]
    ok("server: download the export", c.get(f"/api/bundles/{name}").status_code == 200)
    r = c.post(f"/api/voices/{vid}/bundle", json={"target": "sync"})
    ok("server: export to sync without a folder -> 400", r.status_code == 400)
    data = (ex / name).read_bytes()
    r = c.post("/api/bundles/import", files={"file": ("x.pvoice", data)}, data={"on_clash": "ask"})
    j = r.json()
    ok("server: import of an existing voice -> clash + token", r.status_code == 200 and j["status"] == "clash" and j.get("token"), j)
    r = c.post(f"/api/bundles/import/{j['token']}", json={"on_clash": "rename"})
    ok("server: answer keep both", r.status_code == 200 and r.json()["status"] == "imported" and r.json()["voice"]["id"] != vid, r.text[:200])
    ok("server: imported voice is listed", len(c.get("/api/voices").json()["voices"]) >= 2)
    r = c.post("/api/bundles/import", files={"file": ("x.pvoice", b"nope")})
    ok("server: junk upload -> 400", r.status_code == 400)
    r = c.post("/api/bundles/import", files={"file": ("x.pvoice", data)}, data={"on_clash": "overwrite"})
    ok("server: replace keeps a backup in import-backups", r.status_code == 200 and r.json()["status"] == "imported" and list((server.DATA / "import-backups").glob("*.pvoice")), r.text[:200])
    sync = TMP / "srv-sync"; sync.mkdir()
    r = c.post("/api/sync", json={"folder": str(server.DATA / "voices")})
    ok("server: sync folder inside data -> 400", r.status_code == 400)
    r = c.post("/api/sync", json={"folder": str(sync)})
    ok("server: set sync folder", r.status_code == 200 and r.json()["folder"] == str(sync))
    r = c.post("/api/sync/export-all")
    ok("server: export all to sync", r.status_code == 200 and len(r.json()["exported"]) >= 2, r.text[:200])
    sc = c.get("/api/sync/scan").json()
    ok("server: scan sees them as up to date", sc["items"] and all(i["status"] == "same" for i in sc["items"]), [i["status"] for i in sc["items"]])
    ok("server: sync import rejects path tricks", c.post("/api/sync/import", json={"file": "../x.pvoice"}).status_code == 400)
    # live fx + hotkey endpoints
    j = c.get("/api/livefx").json()
    ok("server: live effect on by default, default binding", j["fx"]["enabled"] and j["binding"] == "Ctrl+Alt+V", j)
    j = c.post("/api/livefx", json={"toggle": True}).json()
    ok("server: toggle -> bypass", j["fx"]["bypass"] is True)
    ok("server: /api/status carries fx", c.get("/api/status").json()["fx"]["bypass"] is True)
    c.post("/api/livefx", json={"enabled": True})
    r = c.post("/api/hotkey", json={"binding": "ctrl+shift+f9"})
    ok("server: save a hotkey", r.status_code == 200 and r.json()["binding"] == "Ctrl+Shift+F9", r.text[:200])
    r = c.post("/api/hotkey", json={"binding": "Q"})
    ok("server: bad hotkey -> 400 with reason", r.status_code == 400 and "Ctrl" in r.json()["detail"])
    r = c.post("/api/hotkey", json={"clear": True})
    ok("server: clear hotkey", r.json()["binding"] == "")
    c.post("/api/hotkey", json={"binding": "Ctrl+Alt+V"})
    # themes
    j = c.post("/api/appearance", json={"theme": "amber"}).json()
    ok("server: set theme", j["theme"] == "amber" and windowframe.load_settings(server.DATA)["theme"] == "amber")
    j = c.post("/api/appearance", json={"action": "next"}).json()
    ok("server: next theme", j["theme"] == windowframe.next_theme("amber"))
    j = c.post("/api/appearance", json={"action": "random"}).json()
    ok("server: random theme is a real theme", j["theme"] in windowframe.THEMES)
    ok("server: unknown theme -> 400", c.post("/api/appearance", json={"theme": "nope"}).status_code == 400)
    # uninstall: dry run only (the server refuses a real run off Windows)
    r = c.post("/api/uninstall/run", json={"mode": "remove_all", "confirm": "nope", "dry_run": True})
    ok("server: uninstall needs the confirm word", r.status_code == 400)
    r = c.post("/api/uninstall/run", json={"mode": "archive", "confirm": "UNINSTALL", "dry_run": True})
    ok("server: archive path needs a verified archive first", r.status_code == 400)
    r = c.post("/api/uninstall/run", json={"mode": "remove_all", "confirm": "UNINSTALL", "dry_run": False})
    ok("server: real run off Windows is forced to a dry run", r.status_code == 200 and r.json()["dry_run"] is True and not (server.APP_ROOT / un.MARKER).exists(), r.text[:300])
    arc = TMP / "srv-archive"
    r = c.post("/api/uninstall/archive", json={"folder": str(arc), "include_untrained": True})
    j = r.json()
    ok("server: archive + verify", r.status_code == 200 and j["ok"] and j["count"] >= 2 and all(i["verified"] for i in j["items"]), r.text[:300])
    r = c.post("/api/uninstall/run", json={"mode": "archive", "confirm": "UNINSTALL", "dry_run": True, "archive_token": j["token"]})
    ok("server: archive path dry run after a verified archive", r.status_code == 200 and r.json()["dry_run"], r.text[:300])
    r = c.post("/api/uninstall/archive", json={"folder": str(server.DATA / "arch")})
    ok("server: archive folder inside the data folder -> 400", r.status_code == 400)
    d = c.get("/api/devices").json()
    ok("server: devices include amd info keys", "amd_notice" in d and "amd" in d)
    os.environ["PV_NO_BROWSER_OPEN"] = "1"
    r = c.post("/api/report", json={"description": "test report", "steps": "none"})
    j = r.json()
    ok("server: report a bug -> zip + capped URL", r.status_code == 200 and Path(j["zip"]).is_file() and j["url_length"] <= 7000 and not j["opened"], r.text[:300])
    ok("server: empty report -> 400", c.post("/api/report", json={"description": "  "}).status_code == 400)
    ok("server: client error logging", c.post("/api/log/client", json={"message": "TypeError: x is undefined", "source": "app.js", "line": 3}).json()["ok"])
    ok("server: crash list endpoint", "crashes" in c.get("/api/report/crashes").json())


# ------------------------------------------------------------------ hotkey + live effect
def test_hotkey():
    ok("hotkey: parse ctrl+alt+v", hk.parse_binding("ctrl+alt+v") == ("Ctrl+Alt+V", hk.MOD_CONTROL | hk.MOD_ALT, ord("V")))
    ok("hotkey: modifier order normalised", hk.normalize("shift + Win + ctrl + f5") == "Ctrl+Shift+Win+F5")
    ok("hotkey: F13 alone is fine", hk.normalize("F13") == "F13")
    ok("hotkey: numpad and punctuation", hk.normalize("Alt+Num5") == "Alt+Num5" and hk.normalize("Ctrl+Alt+/") == "Ctrl+Alt+Slash")
    for bad, why in (("V", "Ctrl"), ("Shift+V", "Ctrl"), ("Ctrl+Alt", "Add a key"), ("Ctrl+V", "paste"), ("Ctrl+Alt+Delete", "reserves"), ("Ctrl+A+B", "one key"), ("Ctrl+Esc", "can't"), ("", "Press")):
        try:
            hk.parse_binding(bad); ok(f"hotkey: rejects {bad!r}", False)
        except hk.BindingError as e:
            ok(f"hotkey: rejects {bad!r}", why.lower() in str(e).lower(), e)
    d = TMP / "hk"; d.mkdir()
    ok("hotkey: default settings", hk.load_settings(d) == {"binding": "Ctrl+Alt+V", "enabled": True, "beep": True})
    hk.save_settings(d, {"binding": "alt+shift+m", "beep": False})
    ok("hotkey: persisted and normalised", hk.load_settings(d) == {"binding": "Alt+Shift+M", "enabled": True, "beep": False})
    hk.save_settings(d, {"binding": ""})
    ok("hotkey: clear persists as empty", hk.load_settings(d)["binding"] == "")
    (d / hk.SETTINGS_NAME).write_text('{"binding": "garbage+++", "enabled": "yes"}')
    ok("hotkey: a broken file falls back to defaults", hk.load_settings(d)["binding"] == "Ctrl+Alt+V" and hk.load_settings(d)["enabled"] is True)
    (d / hk.SETTINGS_NAME).write_text("{not json")
    ok("hotkey: unreadable file -> defaults", hk.load_settings(d)["binding"] == "Ctrl+Alt+V")
    beeps, seen = [], []
    fx = hk.LiveFx(beeper=lambda on: beeps.append(on))
    fx.listeners.append(lambda on: seen.append(on))
    ok("fx: starts ON", fx.enabled and not fx.bypass)
    fx.toggle(beep=True)
    ok("fx: toggle -> bypass, beeps 'off', notifies", fx.bypass and beeps == [False] and seen == [False] and fx.toggles == 1)
    fx.set(False)
    ok("fx: setting the same state is not a change", fx.toggles == 1 and seen == [False])
    fx.toggle(source="hotkey", beep=False)
    ok("fx: toggle back, no beep when off", fx.enabled and beeps == [False] and fx.public()["source"] == "hotkey")

    class FakeBackend:
        def __init__(self, taken=()):
            self.calls, self.taken, self.on_hotkey = [], set(taken), None
        def available(self): return True
        def register(self, mods, vk):
            self.calls.append((mods, vk))
            if (mods, vk) in self.taken:
                return False, "Another program already uses this key combination. Pick a different one."
            return True, None
        def stop(self): pass
    d2 = TMP / "hk2"; d2.mkdir()
    fx2 = hk.LiveFx(); be = FakeBackend(taken={(hk.MOD_CONTROL | hk.MOD_ALT, ord("K"))})
    m = hk.HotkeyManager(d2, fx2, backend=be)
    p = m.apply()
    ok("manager: registers the default", p["registered"] and be.calls[-1] == (hk.MOD_CONTROL | hk.MOD_ALT, ord("V")))
    be.on_hotkey()
    ok("manager: a press toggles the effect", fx2.bypass and m.state["presses"] == 1)
    p = m.update({"binding": "Ctrl+Alt+K"})
    ok("manager: taken combination -> clear error", not p["registered"] and "already uses" in (p["error"] or ""), p["error"])
    p = m.update({"enabled": False})
    ok("manager: disabled -> unregistered", not p["registered"] and be.calls[-1] == (None, None))
    p = m.update({"enabled": True, "binding": "Ctrl+Alt+V"})
    ok("manager: re-enabled", p["registered"])

    class NoWin(FakeBackend):
        def available(self): return False
    m3 = hk.HotkeyManager(TMP / "hk3", hk.LiveFx(), backend=NoWin())
    p = m3.apply()
    ok("manager: off Windows -> not global, explains", not p["global"] and not p["registered"] and "focused" in p["note"])
    ok("manager: real backend is a no-op off Windows", hk.WinBackend().available() is (sys.platform.startswith("win")))


# ------------------------------------------------------------------ themes
def test_themes():
    ok("themes: at least 5 built-in themes", len(windowframe.THEMES) >= 5, list(windowframe.THEMES))
    ok("themes: each has caption / border / text colours", all(set(("caption", "border", "text", "dark", "label")) <= set(t) for t in windowframe.THEMES.values()))
    css = (ROOT / "static" / "style.css").read_text()
    ok("themes: every non-default theme has a CSS palette", all(f'html[data-theme="{k}"]' in css for k in windowframe.THEMES if k != "phantom"))
    ok("themes: title bar, cards and buttons use the variables", ".titlebar{background:linear-gradient(180deg,var(--tb1),var(--tb2))}" in css and "var(--card-end)" in css and "var(--acc-b)" in css)
    ok("themes: no hard-coded accent left in the base css", "rgba(124,108,255," not in css.split("1.4.3: themes")[0].replace(":root{--bg", "", 1).split("\n", 1)[1])
    d = TMP / "th"; d.mkdir()
    ok("themes: default is phantom", windowframe.load_settings(d)["theme"] == "phantom")
    windowframe.save_settings(d, {"theme": "neon"})
    ok("themes: persisted", windowframe.load_settings(d)["theme"] == "neon" and windowframe.public(d)["theme"] == "neon")
    windowframe.save_settings(d, {"theme": "bogus"})
    ok("themes: unknown theme is ignored", windowframe.load_settings(d)["theme"] == "neon")
    seq = [windowframe.next_theme(t) for t in windowframe.THEME_ORDER]
    ok("themes: next rotates through all and wraps", seq == windowframe.THEME_ORDER[1:] + windowframe.THEME_ORDER[:1])
    rng = random.Random(1)
    ok("themes: random never repeats the current one", all(windowframe.random_theme("amber", rng) != "amber" for _ in range(30)))
    calls = []
    windowframe.apply_dwm("x", attempts=1, delay=0, dwm=lambda h, a, v: (calls.append((a, v)), 0)[1], find=lambda t: 7, theme="daylight")
    got = dict(calls)
    ok("themes: native frame follows the theme (light mode, caption, border)", got[windowframe.DWMWA_USE_IMMERSIVE_DARK_MODE] == 0 and got[windowframe.DWMWA_CAPTION_COLOR] == windowframe.colorref("#f4f6fb")
       and got[windowframe.DWMWA_BORDER_COLOR] == windowframe.colorref("#5a4bff"), got)


# ------------------------------------------------------------------ Clean Uninstall (temp dirs, dry runs)
def fake_install(name: str, data_inside=True):
    inst = TMP / name / "Phantom Voices"
    inst.mkdir(parents=True)
    for f in ("server.py", "launcher.py", "version.txt"):
        (inst / f).write_text("x")
    (inst / "static").mkdir(); (inst / "venv").mkdir()
    data = inst / "data" if data_inside else TMP / name / "AppData" / "VoiceCloneStudio"
    (data / "voices").mkdir(parents=True); (data / "library").mkdir()
    return inst, data


def test_uninstall():
    inst, data = fake_install("un1")
    p = un.plan("remove_all", inst, data)
    ok("uninstall: remove everything (folder install) deletes the install folder incl. data", p["method"] == "helper" and p["delete"] == [str(inst.resolve())] and p["remove_data"], p["delete"])
    p = un.plan("archive", inst, data)
    ok("uninstall: archive path keeps data/ and deletes the rest", str(data.resolve()) in p["keep"] and str(data.resolve()) not in p["delete"] and str((inst / "venv").resolve()) in p["delete"], p)
    inst2, data2 = fake_install("un2", data_inside=False)
    (inst2 / "unins000.exe").write_bytes(b"MZ")
    p = un.plan("remove_all", inst2, data2, frozen=True)
    ok("uninstall: installed app uses unins000.exe", p["method"] == "uninstaller" and p["uninstaller"].endswith("unins000.exe") and str(data2.resolve()) in p["delete"])
    m = un.write_marker(p)
    mk = un.read_marker(inst2)
    ok("uninstall: marker says remove_data true", m.name == "uninstall_mode.json" and mk["remove_data"] is True and mk["mode"] == "remove_all" and mk["data_dir"] == str(data2.resolve()), mk)
    p2 = un.plan("archive", inst2, data2, frozen=True)
    un.write_marker(p2)
    ok("uninstall: marker says remove_data false for the archive path", un.read_marker(inst2)["remove_data"] is False and str(data2.resolve()) in p2["keep"])
    ok("uninstall: marker is plain ASCII JSON", (inst2 / un.MARKER).read_bytes().isascii())
    # every delete target stays inside the two folders, for every combination
    allp = [un.plan(mo, i, d, remove_data=rd) for mo in un.MODES for (i, d) in ((inst, data), (inst2, data2)) for rd in (True, False)]
    ok("uninstall: dry-run deletion lists never escape the install/data folders",
       all(un.inside(x, pl["install_dir"]) or un.inside(x, pl["data_dir"]) for pl in allp for x in pl["delete"]), [pl["delete"] for pl in allp])
    for bad, label in ((Path.home(), "home folder"), (Path("/"), "root"), (TMP, "a random folder")):
        try:
            un.plan("remove_all", bad, data); ok(f"uninstall: refuses {label} as install folder", False)
        except un.UninstallError:
            ok(f"uninstall: refuses {label} as install folder", True)
    try:
        un.plan("remove_all", inst, Path.home()); ok("uninstall: refuses home as data folder", False)
    except un.UninstallError:
        ok("uninstall: refuses home as data folder", True)
    try:
        un.plan("archive", inst, data, archive_dir=str(data / "arch")); ok("uninstall: archive inside the data folder is refused", False)
    except un.UninstallError:
        ok("uninstall: archive inside the data folder is refused", True)
    try:
        un.plan("nope", inst, data); ok("uninstall: unknown mode refused", False)
    except un.UninstallError:
        ok("uninstall: unknown mode refused", True)
    # dry run: nothing launched, nothing written
    launched = []
    r = un.run(un.plan("remove_all", inst, data), dry_run=True, pid=1234, platform="win32", popen=lambda *a, **k: launched.append(a))
    ok("uninstall: dry run launches nothing and writes no marker", not launched and r["dry_run"] and not (inst / un.MARKER).exists())
    ok("uninstall: helper .bat waits for the app and only deletes planned paths", "PID eq 1234" in r["script"] and f'rmdir /s /q "{inst.resolve()}"' in r["script"] and r["script"].isascii() and "\r\n" in r["script"])
    sh = un.run(un.plan("archive", inst, data), dry_run=True, pid=99, platform="linux")["script"]
    ok("uninstall: helper .sh for the archive path never mentions the data folder", str(data.resolve()) not in sh and "kill -0 99" in sh)
    # run (not dry) with a fake popen in a temp install: marker written, uninstaller "started", nothing deleted by us
    r = un.run(p, dry_run=False, platform="win32", popen=lambda *a, **k: launched.append(a))
    ok("uninstall: real run (fake launcher) starts unins000.exe and writes the marker", launched and launched[-1][0][0].endswith("unins000.exe") and (inst2 / un.MARKER).exists() and inst2.exists() and data2.exists())
    # archive-then-verify
    a, liba, vid = make_data("un-arch")
    voices = [{"id": vid, "name": "Joshua Graham", "trained": True}, {"id": "bbbbbbbbbbbb", "name": "Untrained", "trained": False}]
    arc = TMP / "un-archive"
    res = un.archive_voices(voices, str(arc), lambda v, f: pv.export_voice(a, v, Path(f) / pv.bundle_filename("J", v), "1.4.3", library=liba, include_library=False), pv.validate)
    ok("archive: only trained voices, verified, path reported", res["ok"] and res["count"] == 1 and res["items"][0]["verified"] and Path(res["items"][0]["path"]).is_file() and res["folder"] == str(arc.resolve()), res)

    def bad_export(v, f):
        out = Path(f) / "bad.pvoice"
        pv.export_voice(a, vid, out, "1.4.3", library=liba)
        with open(out, "r+b") as fh:          # damage it after writing
            fh.seek(200); fh.write(b"XXXXXXXX")
        return {"path": str(out), "bytes": out.stat().st_size}
    res = un.archive_voices(voices, str(TMP / "un-archive2"), bad_export, pv.validate)
    ok("archive: a damaged archive is caught by verification (blocks uninstall)", not res["ok"] and res["items"][0]["error"], res["items"][0])


# ------------------------------------------------------------------ AMD
def test_amd():
    cases = {
        "AMD Radeon RX 7900 XTX": ("rx7000", True), "AMD Radeon RX 7600": ("rx7000", True),
        "AMD Radeon RX 9070 XT": ("rx9000", True), "AMD Radeon PRO W7800": ("pro_w7000", True),
        "AMD Radeon(TM) 890M Graphics": ("ryzen_ai", True), "AMD Ryzen AI 9 HX 370 w/ Radeon 890M": ("ryzen_ai", True),
        "AMD Radeon 8060S Graphics": ("ryzen_ai", True),
        "AMD Radeon RX 6700 XT": ("rx6000", False), "AMD Radeon RX 6900 XT": ("rx6000", False), "Radeon RX 580 Series": ("other", False),
        "AMD Radeon RX 5700": ("rx5000", False), "Radeon RX Vega": ("gcn", False), "AMD Radeon(TM) Graphics": ("igpu", False),
        "AMD Radeon 780M Graphics": ("igpu", False),
    }
    for name, (fam, planned) in cases.items():
        c = amd_gpu.classify(name)
        ok(f"amd: {name} -> {fam}, planned={planned}", c["planned"] is planned and (c["family"] == fam or not planned and fam == "other"), c["family"])
    c = amd_gpu.classify("AMD Radeon RX 6700 XT")
    ok("amd: off-list card gets both messages", c["messages"][0] == "AMD GPU detected (AMD Radeon RX 6700 XT). AMD acceleration is coming in 1.5.0; running on CPU for now."
       and c["messages"][1] == "This card isn't on AMD's official ROCm list, so it will use a slower fallback (DirectML or CPU).")
    ok("amd: planned card gets only the first", len(amd_gpu.classify("AMD Radeon RX 7800 XT")["messages"]) == 1)
    ok("amd: vendor check", amd_gpu.is_amd("AMD Radeon RX 6600") and not amd_gpu.is_amd("NVIDIA GeForce RTX 2070 SUPER") and not amd_gpu.is_amd("Intel(R) UHD Graphics 770"))

    class R:
        def __init__(self, out, rc=0): self.stdout, self.returncode = out, rc
    cim = json.dumps([{"Name": "NVIDIA GeForce RTX 2070 SUPER", "AdapterCompatibility": "NVIDIA"}, {"Name": "AMD Radeon RX 6700 XT", "AdapterCompatibility": "Advanced Micro Devices, Inc."}])
    d = amd_gpu.detect(runner=lambda cmd: R(cim), platform="win32")
    ok("amd: Get-CimInstance JSON parsed, NVIDIA ignored", [x["name"] for x in d["cards"]] == ["AMD Radeon RX 6700 XT"], d)
    one = json.dumps({"Name": "AMD Radeon RX 7900 XT", "AdapterCompatibility": "Advanced Micro Devices, Inc."})
    ok("amd: a single adapter (JSON object) parsed", amd_gpu.detect(runner=lambda cmd: R(one), platform="win32")["cards"][0]["planned"])
    def ps_fails(cmd):
        if cmd[0] == "powershell":
            raise FileNotFoundError("powershell")
        return R("Node,AdapterCompatibility,DriverVersion,Name\nPC,Advanced Micro Devices Inc.,31.0,AMD Radeon RX 9070\n")
    ok("amd: wmic fallback", amd_gpu.detect(runner=ps_fails, platform="win32")["cards"][0]["family"] == "rx9000")
    def boom(cmd):
        raise OSError("nope")
    ok("amd: failures never raise", amd_gpu.detect(runner=boom, platform="win32")["cards"] == [])
    ok("amd: notice only without CUDA", amd_gpu.notice(d, cuda_present=True) is None and "1.5.0" in amd_gpu.notice(d, cuda_present=False)["text"])
    rows = amd_gpu.device_entries(d)
    ok("amd: device picker lists the card as not yet supported", rows and rows[0]["disabled"] and "not yet supported" in rows[0]["label"])
    readme = (ROOT / "README.md").read_text()
    ok("amd: README has an AMD GPUs section", "## AMD GPUs" in readme and "1.5.0" in readme)

# ------------------------------------------------------------------ logs + Report a bug
def test_bugreport():
    import logging
    from urllib.parse import urlparse, parse_qs
    data, lib, vid = make_data("bug")
    # setup + log + crash file
    path = bugreport.setup_logging(data, tee=False)
    logging.getLogger("pv").error("Seed-VC worker failed for /home/austin/secret/thing.wav")
    for h in logging.getLogger().handlers:
        h.flush()
    ok("logs: rotating app.log in data/logs", path == data / "logs" / "app.log" and path.is_file() and "Seed-VC worker failed" in path.read_text())
    h = bugreport._installed["handler"]
    ok("logs: 1 MB x 5 rotation", h.maxBytes == 1024 * 1024 and h.backupCount == 5)
    try:
        raise RuntimeError("boom at C:\\Users\\Austin\\AppData\\Roaming\\VoiceCloneStudio\\voices")
    except RuntimeError as e:
        cp = bugreport.write_crash(data, type(e), e, e.__traceback__, "pv-test")
    ok("crash: crash file written", cp and cp.name.startswith("crash-") and "RuntimeError" in cp.read_text())
    pend = bugreport.pending_crashes(data, before=time.time() + 5)
    ok("crash: shown as pending at next start", len(pend) == 1 and "boom" in pend[0]["summary"], pend)
    ok("crash: a crash during this run isn't 'closed unexpectedly' yet", bugreport.pending_crashes(data, before=bugreport.PROCESS_START - 3600) == [])
    bugreport.dismiss_crashes(data)
    ok("crash: dismiss clears it", bugreport.pending_crashes(data, before=time.time() + 5) == [])
    # scrubbing
    paths = {"<DATA>": str(data), "<HOME>": "/home/austin"}
    txt = ("data at " + str(data) + "/voices, home /home/austin/x, win C:\\Users\\Austin Leidy\\Desktop\\a.wav, C:/Users/austin/AppData, "
           "user austin logged in, mail austin@example.com, keep austinite")
    sc = bugreport.scrub(txt, paths, user="austin")
    ok("scrub: data folder and home replaced", "<DATA>/voices" in sc and "/home/" not in sc.replace("/home/<USER>", "") and str(data) not in sc, sc)
    ok("scrub: Windows user folders blanked", "Austin Leidy" not in sc and "C:/Users/<USER>" in sc and "C:\\Users\\<USER>" in sc, sc)
    ok("scrub: bare user name and email removed, other words kept", " austin " not in sc and "<EMAIL>" in sc and "austinite" in sc, sc)
    # the report zip
    (data / "tts-worker.log").write_text("tts line /home/austin/models\n")
    res = bugreport.build_report(data, "Live stopped at /home/austin/thing", "1. start live", app_version="1.4.3",
                                 info={"gpu": "NVIDIA GeForce RTX 2070 SUPER", "vram_mb": 8192}, settings={"sync": {"folder": "/home/austin/OneDrive"}},
                                 extra_logs={"tts-worker": data / "tts-worker.log", "voice-sample": data / "voices" / vid / "ref.wav"}, paths=paths, user="austin")
    z = zipfile.ZipFile(res["path"])
    names = z.namelist()
    allt = b"".join(z.read(n) for n in names)
    ok("report: zip in data/reports", Path(res["path"]).parent == data / "reports" and Path(res["path"]).is_file())
    ok("report: has description, system, settings, log tail, crash files", {"description.txt", "system.json", "settings.json", "logs/app.log.txt"} <= set(names) and any(n.startswith("crashes/") for n in names), names)
    ok("report: no audio, model or library files", not any(n.endswith((".wav", ".pth", ".pvoice", ".mp3", ".flac")) for n in names) and b"RIFF" not in allt and all(n.endswith(bugreport.ALLOWED_SUFFIXES) for n in names), names)
    ok("report: no user name or real paths inside", b"austin" not in allt.lower().replace(b"austinite", b"") and str(data).encode() not in allt)
    sysj = json.loads(z.read("system.json"))
    ok("report: versions and GPU recorded", sysj["app_version"] == "1.4.3" and sysj["python"] and sysj["gpu"].startswith("NVIDIA"), sysj)
    # URL
    long_tail = [f"line {i} " + "x" * 250 for i in range(500)]
    u = bugreport.issue_url("Bug: live stops", "d" * 9000, "s" * 9000, sysj, long_tail, res["path"], owner="Smacker2", repo="voice-clone-studio", paths=paths, user="austin")
    ok("issue url: capped under 7000 characters", len(u) <= 7000, len(u))
    ok("issue url: points at the repo's new-issue page", u.startswith("https://github.com/Smacker2/voice-clone-studio/issues/new?title="))
    q = parse_qs(urlparse(u).query)
    ok("issue url: body mentions the zip path to drag in", "Drag that zip" in q["body"][0] and "report-" in q["body"][0], q["body"][0][:300])
    u2 = bugreport.issue_url("t", "short", "", sysj, ["/home/austin/a.log error"], "/home/austin/r.zip", paths=paths, user="austin")
    b2 = parse_qs(urlparse(u2).query)["body"][0]
    ok("issue url: short reports keep the log tail, scrubbed", "error" in b2 and "austin" not in b2.lower(), b2[-200:])


def test_release():
    v = (ROOT / "version.txt").read_text().strip()
    ok("release: version is 1.4.3 or newer", updater.parse_version(v) >= (1, 4, 3), v)
    mani = json.loads((ROOT / "manifest.json").read_text())
    paths = {f["path"] for f in mani["files"]}
    ok("release: manifest lists the new modules", {"portability.py", "hotkey.py", "uninstall.py", "amd_gpu.py"} <= paths, sorted(paths)[:5])
    bad = [f["path"] for f in mani["files"] if updater.sha256_file(ROOT / f["path"]) != f["sha256"]]
    ok("release: every manifest hash matches the files", not bad, bad)


def main():
    tests = [test_hotkey, test_themes, test_uninstall, test_amd, test_bugreport]
    try:
        bundle, a, liba, vid = test_roundtrip()
        test_validation(bundle)
        test_clash(bundle, vid)
        test_sync(bundle, a, liba, vid)
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc()
        ok("portability tests raised", False, f"{type(e).__name__}: {e}")
    for t in tests + [test_server_portability, test_release]:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            ok(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
    passed = sum(1 for r in results if r[0])
    print(f"\n{passed}/{len(results)} portability/1.4.3 tests passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
