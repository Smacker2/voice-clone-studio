"""Tests for 1.4.6 voice pictures: type sniffing, size cap, Pillow square crop, no-Pillow fallback, server endpoints,
and .pvoice export / import (with a picture, and older files without one). Runs on Linux, no GPU."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_training as TT  # noqa: E402

import avatar as av  # noqa: E402
import portability as pv  # noqa: E402

ok, results = TT.ok, TT.results
TMP = Path(tempfile.mkdtemp(prefix="pv-avatar-test-"))


def img_bytes(fmt="JPEG", size=(800, 400), mode="RGB", color=(200, 30, 30)):
    from PIL import Image
    im = Image.new(mode, size, tuple(color) + ((128,) if mode == "RGBA" else ()))
    b = io.BytesIO()
    im.save(b, format=fmt)
    return b.getvalue()


def test_process():
    from PIL import Image
    ok("sniff: jpeg / png / webp by magic bytes", av.sniff(img_bytes("JPEG")) == "jpeg" and av.sniff(img_bytes("PNG")) == "png" and av.sniff(img_bytes("WEBP")) == "webp")
    ok("sniff: gif / text / renamed file refused", av.sniff(b"GIF89a....") is None and av.sniff(b"hello world!") is None)
    data, kind = av.process(img_bytes("JPEG", (800, 400)))
    im = Image.open(io.BytesIO(data))
    ok("process: landscape JPEG -> 512x512 square JPEG", kind == "jpeg" and im.size == (512, 512) and im.format == "JPEG", (kind, im.size))
    data, kind = av.process(img_bytes("PNG", (300, 900), "RGBA"))
    im = Image.open(io.BytesIO(data))
    ok("process: transparent PNG stays PNG with alpha", kind == "png" and im.size == (512, 512) and im.mode == "RGBA")
    data, kind = av.process(img_bytes("WEBP", (1000, 1000)))
    ok("process: WebP accepted (re-encoded)", kind in ("jpeg", "png") and Image.open(io.BytesIO(data)).size == (512, 512))
    src = img_bytes("JPEG", (64, 64)) + b"TRAILING-PAYLOAD" * 10
    data, _ = av.process(src)
    ok("process: re-encoded, so trailing data / metadata is dropped", b"TRAILING-PAYLOAD" not in data)
    for bad, why in ((b"", "empty"), (b"\x89PNG\r\n\x1a\n" + b"\x00" * 50, "corrupt"), (b"<svg></svg>", "svg"),
                     (b"\xff\xd8\xff" + os.urandom(av.MAX_UPLOAD_BYTES), "too big")):
        try:
            av.process(bad); refused = False
        except av.AvatarError:
            refused = True
        ok(f"process: refuses {why}", refused)
    # a PNG labelled as JPEG (magic says png) is simply treated as png; a JPEG body with PNG magic is refused
    fake = b"\x89PNG\r\n\x1a\n" + img_bytes("JPEG")[8:]
    try:
        av.process(fake); refused = False
    except av.AvatarError:
        refused = True
    ok("process: contents must match the type", refused)
    raw = img_bytes("PNG", (40, 40))
    data, kind = av.process(raw, use_pillow=False)
    ok("no Pillow: original kept as-is (type checked)", data == raw and kind == "png")
    try:
        av.process(b"\xff\xd8\xff" + b"0" * (av.MAX_RAW_BYTES + 10), use_pillow=False); refused = False
    except av.AvatarError:
        refused = True
    ok("no Pillow: larger than the raw cap is refused", refused)
    d = TMP / "v"; d.mkdir()
    av.save(d, img_bytes("PNG", (10, 10)), "png")
    m = av.save(d, img_bytes("JPEG", (10, 10)), "jpeg")
    ok("save: one picture per voice (old one replaced)", m["file"] == "avatar.jpg" and av.current(d).name == "avatar.jpg" and not (d / "avatar.png").exists())
    ok("save: valid_file checks name and bytes", av.valid_file(d / "avatar.jpg"))
    (d / "avatar.png").write_bytes(b"not a png")
    ok("valid_file: wrong bytes refused", not av.valid_file(d / "avatar.png"))
    (d / "avatar.png").unlink()
    ok("remove: picture deleted", av.remove(d) and av.current(d) is None)


def test_server():
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    vid = "a7a7a7a7a7a7"
    TT.make_voice(server.VOICES, vid, 8.0)
    v = next(x for x in c.get("/api/voices").json()["voices"] if x["id"] == vid)
    ok("server: a voice without a picture has avatar_url null (placeholder in the UI)", v.get("avatar_url") is None)
    r = c.post(f"/api/voices/{vid}/avatar", files={"file": ("me.jpg", img_bytes("JPEG", (900, 300)), "image/jpeg")})
    ok("server: upload a JPEG", r.status_code == 200 and r.json()["avatar_url"], r.text[:200])
    url = r.json()["avatar_url"]
    g = c.get(url)
    ok("server: picture served with its type", g.status_code == 200 and g.headers["content-type"].startswith("image/jpeg"))
    meta = json.loads((server.VOICES / vid / "meta.json").read_text())
    ok("server: stored in the voice's folder, recorded in meta.json", (server.VOICES / vid / "avatar.jpg").is_file() and meta["avatar"]["file"] == "avatar.jpg")
    r = c.post(f"/api/voices/{vid}/avatar", files={"file": ("evil.png", b"<html>not an image</html>", "image/png")})
    ok("server: a non-image with an image name and type -> 400", r.status_code == 400, r.text[:120])
    r = c.post(f"/api/voices/{vid}/avatar", files={"file": ("p.png", img_bytes("PNG", (50, 80), "RGBA"), "image/png")})
    ok("server: change picture (PNG replaces JPEG)", r.status_code == 200 and (server.VOICES / vid / "avatar.png").is_file() and not (server.VOICES / vid / "avatar.jpg").exists())
    ok("server: cache-busting URL changes", r.json()["avatar_url"] != url)
    lib = c.get("/api/library").json()
    ok("server: Library voices carry avatar_url", any(x["id"] == vid and x.get("avatar_url") for x in lib["voices"]) or not lib["voices"], [x for x in lib["voices"] if x["id"] == vid])
    r = c.delete(f"/api/voices/{vid}/avatar")
    ok("server: remove picture", r.status_code == 200 and r.json()["avatar_url"] is None and av.current(server.VOICES / vid) is None)
    ok("server: picture of a voice without one -> 404", c.get(f"/api/voices/{vid}/avatar").status_code == 404)
    ok("server: bad voice id -> 400", c.post("/api/voices/../avatar", files={"file": ("a.jpg", b"x")}).status_code in (400, 404, 405))
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "static" / "style.css").read_text(encoding="utf-8")
    ok("ui: avatar in the voice list, active-voice chip and Library, with change/remove and a placeholder",
       "avatarEl(v, \"md\")" in js and "avatarEl(sample, \"xs\")" in js and "avatarEl(g.voice" in js and "Change picture" in js
       and "Remove picture" in js and ".avatar.ph" in css and 'accept = "image/jpeg,image/png,image/webp"' in js)


def test_pvoice():
    data = TMP / "a" / "data"
    vid = "b1b2b3b4b5b6"
    TT.make_voice(data / "voices", vid, 10.0)
    vdir = data / "voices" / vid
    blob, kind = av.process(img_bytes("JPEG", (600, 600), color=(10, 200, 90)))
    meta = json.loads((vdir / "meta.json").read_text())
    meta["avatar"] = av.save(vdir, blob, kind)
    (vdir / "meta.json").write_text(json.dumps(meta))
    out = TMP / "a.pvoice"
    pv.export_voice(data, vid, out, "1.4.6")
    names = zipfile.ZipFile(out).namelist()
    ok("pvoice: the picture is exported as voice/avatar.jpg", "voice/avatar.jpg" in names, names)
    data_b = TMP / "b" / "data"; (data_b / "voices").mkdir(parents=True)
    res = pv.import_voice(out, data_b, existing=[])
    nv = res["voice"]
    nd = data_b / "voices" / nv["id"]
    ok("pvoice: import restores the picture byte for byte", (nd / "avatar.jpg").read_bytes() == blob and nv["avatar"]["file"] == "avatar.jpg")
    # an older (1.4.3-1.4.5) file has no picture: still imports, no avatar
    os.remove(vdir / "avatar.jpg")
    meta.pop("avatar"); (vdir / "meta.json").write_text(json.dumps(meta))
    old = TMP / "old.pvoice"
    pv.export_voice(data, vid, old, "1.4.5")
    data_c = TMP / "c" / "data"; (data_c / "voices").mkdir(parents=True)
    res = pv.import_voice(old, data_c, existing=[])
    ok("pvoice: older files without a picture still import (no avatar)", res["status"] == "imported" and "avatar" not in res["voice"]
       and av.current(data_c / "voices" / res["voice"]["id"]) is None)
    # a bundle whose meta claims a picture that is not there: avatar dropped, import fine
    meta["avatar"] = {"file": "avatar.png", "updated": 1}; (vdir / "meta.json").write_text(json.dumps(meta))
    stale = TMP / "stale.pvoice"
    pv.export_voice(data, vid, stale, "1.4.6")
    data_d = TMP / "d" / "data"; (data_d / "voices").mkdir(parents=True)
    res = pv.import_voice(stale, data_d, existing=[])
    ok("pvoice: meta pointing at a missing picture -> avatar dropped", "avatar" not in res["voice"])
    # a 'picture' that is not an image is ignored, the voice still imports
    (vdir / "avatar.webp").write_bytes(b"RIFF\x00\x00\x00\x00NOPE" + b"0" * 100)
    meta.pop("avatar"); (vdir / "meta.json").write_text(json.dumps(meta))
    bad = TMP / "bad.pvoice"
    pv.export_voice(data, vid, bad, "1.4.6")
    data_e = TMP / "e" / "data"; (data_e / "voices").mkdir(parents=True)
    res = pv.import_voice(bad, data_e, existing=[])
    ok("pvoice: a fake picture in a bundle is ignored, voice imported", res["status"] == "imported" and "avatar" not in res["voice"]
       and av.current(data_e / "voices" / res["voice"]["id"]) is None)


def main():
    for t in (test_process, test_server, test_pvoice):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            ok(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
    passed = sum(1 for r in results if r[0])
    print(f"\n{passed}/{len(results)} avatar/1.4.6 tests passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
