"""Voice portability (Phantom Voices 1.4.3): Export voice / Import voice as one .pvoice file, and the sync folder.

A .pvoice file is a zip:
  manifest.json                      format, format_version, app_version, voice {id, name}, exported_at,
                                     exported_from (computer name), fingerprint, files [{path, sha256, size}]
  voice/meta.json                    the voice's name, source and settings (no machine paths)
  voice/ref.wav                      the voice sample (raw)
  voice/ref_prepared.wav (+ .json)   the prepared reference the engine uses (rebuilt automatically if stale)
  voice/avatar.jpg|png|webp          the voice's picture (1.4.6, optional; older files simply have none)
  model/model.pth, model/model.json  the fine-tuned Seed-VC model (only when the voice is trained)
  library/items.json                 the voice's Library records (paths relative to library/)
  library/<item id>.wav              its stored sources and training clips
  training/clips/<name>.wav          pre-1.4.2 training clips that never made it into the Library

Every path inside is relative. Nothing in the bundle refers to the computer it was made on, except the
informational "exported_from" name. Importing validates the format, every member name (no absolute paths, no
"..", no unexpected files), sizes and sha256 hashes before anything is written to the data folder.

The sync folder is only ever a place to drop and pick up .pvoice files (written atomically: temp file, then
rename). It is never used as the live data folder.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import socket
import threading
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

FORMAT = "phantom-voices-voice"
FORMAT_VERSION = 1
EXT = ".pvoice"
MAX_MEMBERS = 5000
MAX_MEMBER_BYTES = 3 * 1024 ** 3          # one file (a trained model is ~0.2-0.4 GB, a 1 h source ~160 MB)
MAX_TOTAL_BYTES = 8 * 1024 ** 3           # everything unpacked
MAX_MANIFEST_BYTES = 4 * 1024 ** 2
MAX_RATIO = 200                            # zip bomb guard: unpacked / packed for any member above 1 MB
TOP_DIRS = ("voice", "model", "library", "training")
VOICE_FILES = ("meta.json", "ref.wav", "ref_prepared.wav", "ref_prepared.json")
AVATAR_FILES = ("avatar.jpg", "avatar.png", "avatar.webp")   # 1.4.6 voice picture (at most one)
ID_RE = re.compile(r"^[0-9a-f]{12}$")
LIB_ID_RE = re.compile(r"^[0-9a-z]{6,16}$")
SAFE_PART = re.compile(r"^[A-Za-z0-9 _.()\-]{1,120}$")
# keys of meta.json that are about this computer (or this copy) only and never travel
LOCAL_META_KEYS = ("sync", "imported")


class BundleError(Exception):
    """A .pvoice file that can't be used. The message is shown to the user."""


# ------------------------------------------------------------------ helpers
def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def safe_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9 _.-]+", "", name or "").strip().replace(" ", "_")
    s = re.sub(r"_+", "_", s).strip("._")
    return (s or "voice")[:40]


def bundle_filename(name: str, vid: str) -> str:
    """Stable per-voice file name, so exporting again replaces the old copy in the sync folder."""
    return f"{safe_name(name)}-{vid[:6]}{EXT}"


def safe_member(name: str) -> str | None:
    """The normalised member path if it is safe to unpack, else None. Rejects absolute paths, drive letters,
    backslashes, '..', empty or odd parts, and anything outside the known top-level folders."""
    if not isinstance(name, str) or not name or len(name) > 300:
        return None
    if "\\" in name or "\x00" in name or name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        return None
    parts = PurePosixPath(name).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        return None
    if name == "manifest.json":
        return name
    if parts[0] not in TOP_DIRS or len(parts) < 2 or len(parts) > 3:
        return None
    if not all(SAFE_PART.match(p) and not p.startswith(".") for p in parts):
        return None
    return "/".join(parts)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_iso(s) -> float:
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return 0.0


def computer_name() -> str:
    try:
        return (platform.node() or socket.gethostname() or "")[:60]
    except Exception:  # noqa: BLE001
        return ""


def _read_json(p: Path):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json(p: Path, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def portable_meta(meta: dict) -> dict:
    m = {k: v for k, v in (meta or {}).items() if k not in LOCAL_META_KEYS}
    return m


# ------------------------------------------------------------------ what belongs to a voice
def collect(data: Path, vid: str, library=None, include_model: bool = True, include_library: bool = True) -> list[tuple[str, Path]]:
    """(path in bundle, file on disk) for everything that makes up one voice."""
    data = Path(data)
    vdir = data / "voices" / vid
    out: list[tuple[str, Path]] = []
    for f in VOICE_FILES:
        if f == "meta.json":
            continue
        p = vdir / f
        if p.is_file():
            out.append((f"voice/{f}", p))
    for f in AVATAR_FILES:
        p = vdir / f
        if p.is_file():
            out.append((f"voice/{f}", p))
            break
    if include_model:
        mdir = data / "models" / "finetuned" / vid
        if (mdir / "model.pth").is_file() and (mdir / "model.json").is_file():
            for p in sorted(mdir.iterdir()):
                if p.is_file() and safe_member(f"model/{p.name}") and not p.name.endswith((".tmp", ".part")):
                    out.append((f"model/{p.name}", p))
    if include_library and library is not None:
        for it in library.items(voice=vid):
            if it.get("external"):
                continue                       # the voice's own sample: it is voice/ref.wav
            p = library.abs_path(it)
            if p.is_file() and LIB_ID_RE.match(str(it.get("id") or "")):
                out.append((f"library/{it['id']}.wav", p))
    clips = data / "training" / vid / "clips"
    if include_library and clips.is_dir():
        for p in sorted(clips.glob("*.wav")):
            if safe_member(f"training/clips/{p.name}"):
                out.append((f"training/clips/{p.name}", p))
    return out


def library_records(library, vid: str) -> list[dict]:
    if library is None:
        return []
    recs = []
    for it in library.items(voice=vid):
        if it.get("external"):
            continue
        r = {k: v for k, v in it.items() if k not in ("file", "voice", "external")}
        r["file"] = f"{it['id']}.wav"
        recs.append(r)
    return recs


def fingerprint(meta: dict, files: list[tuple[str, int]], model_json: dict | None, lib_recs: list[dict]) -> str:
    """Cheap identity of a voice's content (names and sizes, not file hashes) that is the same on every computer.
    Used to tell 'already imported / up to date' from 'changed' without hashing big files on every scan."""
    h = hashlib.sha256()
    h.update(json.dumps({"name": (meta or {}).get("name"), "id": (meta or {}).get("id")}, sort_keys=True).encode())
    for path, size in sorted(files):
        if path.startswith("voice/ref_prepared"):
            continue                           # a cache: rebuilt on demand, may differ between computers
        h.update(f"{path}:{size};".encode())
    mj = {k: v for k, v in (model_json or {}).items() if k != "use"}
    h.update(json.dumps(mj, sort_keys=True, default=str).encode())
    h.update(json.dumps(sorted((r.get("id"), r.get("name"), bool(r.get("train", True))) for r in lib_recs), default=str).encode())
    return h.hexdigest()[:32]


def local_state(data: Path, vid: str, library=None) -> dict | None:
    """fingerprint + last change time of a local voice (for comparing with a bundle in the sync folder)."""
    data = Path(data)
    meta = _read_meta(data, vid)
    if meta is None:
        return None
    files = collect(data, vid, library)
    sizes = []
    newest = 0.0
    for rel, p in files:
        try:
            st = p.stat()
        except OSError:
            continue
        sizes.append((rel, st.st_size))
        if not rel.startswith("voice/ref_prepared"):
            newest = max(newest, st.st_mtime)
    try:
        newest = max(newest, (data / "voices" / vid / "meta.json").stat().st_mtime)
    except OSError:
        pass
    mj = _read_json(data / "models" / "finetuned" / vid / "model.json") if any(r.startswith("model/") for r, _ in sizes) else None
    sync = meta.get("sync") or {}
    baseline = max(parse_iso(sync.get("exported_at")), parse_iso((meta.get("imported") or {}).get("at")))
    return {"fingerprint": fingerprint(meta, sizes, mj, library_records(library, vid)), "changed": newest,
            "sync": sync, "baseline": baseline}


def _read_meta(data: Path, vid: str) -> dict | None:
    m = _read_json(Path(data) / "voices" / vid / "meta.json")
    return m if isinstance(m, dict) else None


# ------------------------------------------------------------------ export
def export_voice(data: Path, vid: str, out_path: Path, app_version: str, library=None, include_model: bool = True,
                 include_library: bool = True) -> dict:
    """Write <voice>.pvoice atomically (a .part file next to it, then rename). Returns a summary."""
    data, out_path = Path(data), Path(out_path)
    meta = _read_meta(data, vid)
    if meta is None or not (data / "voices" / vid / "ref.wav").is_file():
        raise BundleError("Voice not found (it may have been deleted).")
    pmeta = portable_meta(meta)
    files = collect(data, vid, library, include_model, include_library)
    recs = library_records(library, vid) if include_library else []
    have = {rel for rel, _ in files}
    recs = [r for r in recs if f"library/{r['id']}.wav" in have]
    entries = []
    for rel, p in files:
        entries.append({"path": rel, "sha256": sha256_file(p), "size": p.stat().st_size})
    blobs = {"voice/meta.json": json.dumps(pmeta, indent=2).encode("utf-8")}
    if recs:
        blobs["library/items.json"] = json.dumps({"items": recs}, indent=1).encode("utf-8")
    for rel, b in blobs.items():
        entries.append({"path": rel, "sha256": hashlib.sha256(b).hexdigest(), "size": len(b)})
    mj = _read_json(data / "models" / "finetuned" / vid / "model.json") if any(r.startswith("model/") for r in have) else None
    fp = fingerprint(pmeta, [(e["path"], e["size"]) for e in entries if e["path"] in have], mj, recs)
    manifest = {
        "format": FORMAT, "format_version": FORMAT_VERSION, "app_version": str(app_version),
        "voice": {"id": vid, "name": pmeta.get("name") or vid},
        "exported_at": now_iso(), "exported_from": computer_name(), "fingerprint": fp,
        "trained": bool(mj), "library_items": len(recs),
        "total_bytes": sum(e["size"] for e in entries), "files": sorted(entries, key=lambda e: e["path"]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = out_path.with_name(out_path.name + f".{uuid.uuid4().hex[:6]}.part")
    try:
        with zipfile.ZipFile(part, "w", allowZip64=True) as z:
            z.writestr("manifest.json", json.dumps(manifest, indent=2), compress_type=zipfile.ZIP_DEFLATED)
            for rel, b in blobs.items():
                z.writestr(rel, b, compress_type=zipfile.ZIP_DEFLATED)
            for rel, p in files:
                # audio and model weights barely compress; storing them keeps export and import fast
                z.write(p, rel, compress_type=zipfile.ZIP_STORED)
        with open(part, "rb+") as f:
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(part, out_path)
    except BaseException:
        try:
            part.unlink()
        except OSError:
            pass
        raise
    try:   # remember what was exported, so the sync list does not offer our own export back to us
        meta["sync"] = {**(meta.get("sync") or {}), "fingerprint": fp, "exported_at": manifest["exported_at"]}
        _write_json(data / "voices" / vid / "meta.json", meta)
    except OSError:
        pass
    return {"path": str(out_path), "name": out_path.name, "bytes": out_path.stat().st_size, "files": len(entries),
            "trained": manifest["trained"], "library_items": len(recs), "fingerprint": fp,
            "voice": manifest["voice"], "exported_at": manifest["exported_at"]}


# ------------------------------------------------------------------ reading / validating
def read_manifest(path: Path) -> dict:
    """Open a bundle and check its manifest and member names (cheap: no file data is read). Raises BundleError."""
    path = Path(path)
    try:
        z = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as e:
        raise BundleError(f"This is not a Phantom Voices voice file ({type(e).__name__}).")
    with z:
        return _check_manifest(z)


def _check_manifest(z: zipfile.ZipFile) -> dict:
    infos = z.infolist()
    if len(infos) > MAX_MEMBERS:
        raise BundleError("The voice file has too many entries.")
    names = {}
    for i in infos:
        if i.is_dir():
            continue
        s = safe_member(i.filename)
        if s is None:
            raise BundleError(f"The voice file contains an unsafe path ({i.filename[:80]!r}). Nothing was imported.")
        if s in names:
            raise BundleError("The voice file lists the same entry twice.")
        names[s] = i
    mi = names.get("manifest.json")
    if mi is None:
        raise BundleError("This is not a Phantom Voices voice file (no manifest).")
    if mi.file_size > MAX_MANIFEST_BYTES:
        raise BundleError("The voice file's manifest is too large.")
    try:
        man = json.loads(z.read(mi).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, zipfile.BadZipFile) as e:
        raise BundleError(f"The voice file's manifest can't be read ({type(e).__name__}).")
    if not isinstance(man, dict) or man.get("format") != FORMAT:
        raise BundleError("This is not a Phantom Voices voice file.")
    fv = man.get("format_version")
    if not isinstance(fv, int) or fv < 1:
        raise BundleError("The voice file has no valid format version.")
    if fv > FORMAT_VERSION:
        raise BundleError(f"This voice file was made by a newer Phantom Voices (format {fv}). Update the app, then import it again.")
    v = man.get("voice") or {}
    if not isinstance(v, dict) or not ID_RE.match(str(v.get("id") or "")) or not str(v.get("name") or "").strip():
        raise BundleError("The voice file does not say which voice it holds.")
    files = man.get("files")
    if not isinstance(files, list) or not files:
        raise BundleError("The voice file lists no files.")
    listed = {}
    total = 0
    for e in files:
        if not isinstance(e, dict):
            raise BundleError("The voice file's file list is damaged.")
        p = safe_member(str(e.get("path") or ""))
        if p is None or p == "manifest.json":
            raise BundleError(f"The voice file lists an unsafe path ({str(e.get('path'))[:80]!r}).")
        size, sha = e.get("size"), str(e.get("sha256") or "")
        if not isinstance(size, int) or size < 0 or size > MAX_MEMBER_BYTES:
            raise BundleError(f"{p}: size is missing or too large.")
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise BundleError(f"{p}: no valid checksum.")
        if p in listed:
            raise BundleError("The voice file lists the same entry twice.")
        listed[p] = {"size": size, "sha256": sha}
        total += size
    if total > MAX_TOTAL_BYTES:
        raise BundleError(f"The voice file is too large to import ({total / 1e9:.1f} GB unpacked).")
    extra = set(names) - set(listed) - {"manifest.json"}
    if extra:
        raise BundleError(f"The voice file contains files that are not in its manifest ({sorted(extra)[0]}).")
    missing = set(listed) - set(names)
    if missing:
        raise BundleError(f"The voice file is incomplete ({sorted(missing)[0]} is missing). Export it again.")
    for p, e in listed.items():
        zi = names[p]
        if zi.file_size != e["size"]:
            raise BundleError(f"{p}: size does not match the manifest. The file may be damaged; export it again.")
        if zi.file_size > (1 << 20) and zi.compress_size and zi.file_size / max(1, zi.compress_size) > MAX_RATIO:
            raise BundleError(f"{p}: suspicious compression ratio. Nothing was imported.")
    for need in ("voice/meta.json", "voice/ref.wav"):
        if need not in listed:
            raise BundleError(f"The voice file has no {need.split('/')[-1]}.")
    man["_listed"] = listed
    return man


def validate(path: Path) -> dict:
    """Full check: manifest, names, sizes and every sha256. Raises BundleError. Returns the manifest."""
    path = Path(path)
    try:
        z = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as e:
        raise BundleError(f"This is not a Phantom Voices voice file ({type(e).__name__}).")
    with z:
        man = _check_manifest(z)
        for p, e in man["_listed"].items():
            h = hashlib.sha256()
            n = 0
            try:
                with z.open(p) as f:
                    while True:
                        b = f.read(1 << 20)
                        if not b:
                            break
                        n += len(b)
                        if n > e["size"]:
                            raise BundleError(f"{p}: larger than the manifest says.")
                        h.update(b)
            except (zipfile.BadZipFile, OSError, EOFError) as ex:
                raise BundleError(f"{p}: can't be read ({type(ex).__name__}). The file may be damaged.")
            if h.hexdigest() != e["sha256"]:
                raise BundleError(f"{p}: checksum does not match. The file is damaged or was changed; export it again.")
    return man


def public_manifest(man: dict) -> dict:
    return {k: v for k, v in man.items() if not k.startswith("_") and k != "files"} | {"file_count": len(man.get("files") or [])}


# ------------------------------------------------------------------ import
def find_clash(data: Path, man: dict, existing: list[dict]) -> dict | None:
    """A local voice with the same id (the same voice, e.g. from another computer) or the same name."""
    v = man["voice"]
    for m in existing:
        if m.get("id") == v["id"]:
            return {"kind": "same_voice", "id": m["id"], "name": m.get("name")}
    for m in existing:
        if (m.get("name") or "").strip().lower() == str(v["name"]).strip().lower():
            return {"kind": "same_name", "id": m["id"], "name": m.get("name")}
    return None


def unique_name(name: str, existing: list[dict]) -> str:
    taken = {(m.get("name") or "").strip().lower() for m in existing}
    if name.strip().lower() not in taken:
        return name
    n = 2
    base = re.sub(r" \(\d+\)$", "", name).strip()
    while f"{base} ({n})".lower() in taken:
        n += 1
    return f"{base} ({n})"[:60]


def import_voice(path: Path, data: Path, library=None, existing: list[dict] | None = None, on_clash: str = "ask",
                 new_name: str | None = None, remove_voice=None, validated: dict | None = None) -> dict:
    """Validate and unpack a bundle into the data folder.

    on_clash: "ask" (default: nothing is written; returns {"status": "clash", ...}), "rename" (keep both: the
    imported copy gets a new id and a free name) or "overwrite" (the existing voice is set aside, then replaced).
    remove_voice(vid) is called to set the clashing local voice aside when overwriting.
    Returns {"status": "imported", "voice": meta, ...}."""
    path, data = Path(path), Path(data)
    existing = list(existing or [])
    man = validated or validate(path)
    clash = find_clash(data, man, existing)
    if clash and on_clash not in ("rename", "overwrite"):
        return {"status": "clash", "clash": clash, "manifest": public_manifest(man)}
    vid = man["voice"]["id"]
    name = (new_name or man["voice"]["name"]).strip()[:60] or "Voice"
    if clash and on_clash == "rename":
        vid = uuid.uuid4().hex[:12]
        while (data / "voices" / vid).exists():
            vid = uuid.uuid4().hex[:12]
        name = unique_name(name, existing)
    elif clash and on_clash == "overwrite":
        if remove_voice is not None:
            remove_voice(clash["id"])
        existing = [m for m in existing if m.get("id") != clash["id"]]
        name = unique_name(name, existing)
    elif (data / "voices" / vid).exists():
        # a leftover folder with no usable meta (not in 'existing'): never merge into it
        vid = uuid.uuid4().hex[:12]
    stage = data / "tmp" / f"import-{uuid.uuid4().hex[:8]}"
    stage.mkdir(parents=True, exist_ok=True)
    try:
        listed = man["_listed"]
        with zipfile.ZipFile(path) as z:
            for rel in listed:
                dest = stage.joinpath(*rel.split("/"))
                if stage.resolve() not in dest.resolve().parents:
                    raise BundleError("Unsafe path in the voice file.")
                dest.parent.mkdir(parents=True, exist_ok=True)
                h = hashlib.sha256()
                with z.open(rel) as src, open(dest, "wb") as out:
                    while True:
                        b = src.read(1 << 20)
                        if not b:
                            break
                        h.update(b)
                        out.write(b)
                if h.hexdigest() != listed[rel]["sha256"]:   # the file changed between validation and unpacking
                    raise BundleError(f"{rel}: checksum does not match.")
        meta = _read_json(stage / "voice" / "meta.json")
        if not isinstance(meta, dict):
            raise BundleError("The voice's settings (meta.json) can't be read.")
        meta = portable_meta(meta)
        try:
            import soundfile as sf
            info = sf.info(str(stage / "voice" / "ref.wav"))
            if info.frames <= 0:
                raise ValueError("empty")
        except Exception as e:  # noqa: BLE001
            raise BundleError(f"The voice sample in this file can't be read as audio ({type(e).__name__}).")
        # ---- move into place
        vdir = data / "voices" / vid
        vdir.mkdir(parents=True, exist_ok=False)
        for f in ("ref.wav", "ref_prepared.wav", "ref_prepared.json"):
            if (stage / "voice" / f).is_file():
                shutil.move(str(stage / "voice" / f), str(vdir / f))
        _refresh_prepared_cache(vdir)
        # 1.4.6 picture: only a real JPEG/PNG/WebP under its own name is taken; anything else is ignored
        meta.pop("avatar", None)
        for f in AVATAR_FILES:
            src = stage / "voice" / f
            if src.is_file() and _avatar_ok(src):
                shutil.move(str(src), str(vdir / f))
                meta["avatar"] = {"file": f, "updated": int(time.time() * 1000)}
                break
        mdir_src = stage / "model"
        trained = False
        if (mdir_src / "model.pth").is_file() and (mdir_src / "model.json").is_file():
            mdir = data / "models" / "finetuned" / vid
            if mdir.exists():
                shutil.rmtree(mdir, ignore_errors=True)
            mdir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(mdir_src), str(mdir))
            trained = True
        # library items
        id_map = {}
        lib_n = 0
        recs = (_read_json(stage / "library" / "items.json") or {}).get("items") or []
        if library is not None and isinstance(recs, list):
            id_map, lib_n = library.import_items(vid, name, recs, stage / "library")
        old_clips = stage / "training" / "clips"
        if old_clips.is_dir():
            if library is not None:
                for p in sorted(old_clips.glob("*.wav")):
                    try:
                        library.add_file(p, voice=vid, voice_name=name, role="clip", kind="clip", original=p.name, name=p.name)
                        lib_n += 1
                    except Exception:  # noqa: BLE001
                        pass
            else:
                d = data / "training" / vid / "clips"
                d.mkdir(parents=True, exist_ok=True)
                for p in sorted(old_clips.glob("*.wav")):
                    shutil.move(str(p), str(d / p.name))
        if meta.get("source_item"):
            meta["source_item"] = id_map.get(meta["source_item"])
            if not meta["source_item"]:
                meta.pop("source_item", None)
                meta.pop("source_window", None)
        meta.update(id=vid, name=name)
        meta["imported"] = {"at": now_iso(), "from": man.get("exported_from") or "", "exported_at": man.get("exported_at"),
                            "app_version": man.get("app_version"), "original_id": man["voice"]["id"]}
        meta["sync"] = {"fingerprint": man.get("fingerprint"), "exported_at": man.get("exported_at")}
        meta.setdefault("created", now_iso())
        _write_json(vdir / "meta.json", meta)
        if library is not None and not meta.get("source_item"):
            try:
                library.add_external_sample(vid, name, vdir / "ref.wav", meta)
            except Exception:  # noqa: BLE001
                pass
        return {"status": "imported", "voice": meta, "trained": trained, "library_items": lib_n,
                "renamed": bool(clash and on_clash == "rename"), "replaced": clash["id"] if clash and on_clash == "overwrite" else None,
                "manifest": public_manifest(man)}
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _avatar_ok(p: Path) -> bool:
    try:
        import avatar
        return avatar.valid_file(p)
    except Exception:  # noqa: BLE001
        return False


def _refresh_prepared_cache(vdir: Path) -> None:
    """The prepared-reference cache is keyed on ref.wav's size and mtime. Unpacking gives ref.wav a new mtime, so
    point the cache at it (same content, verified by hash) instead of re-preparing. If the algorithm version
    differs, refprep rebuilds it on first use anyway."""
    pj, ref = vdir / "ref_prepared.json", vdir / "ref.wav"
    d = _read_json(pj)
    if not isinstance(d, dict) or not (vdir / "ref_prepared.wav").is_file():
        for f in ("ref_prepared.json", "ref_prepared.wav"):
            try:
                (vdir / f).unlink()
            except OSError:
                pass
        return
    try:
        st = ref.stat()
        d.update(size=st.st_size, mtime=int(st.st_mtime))
        pj.write_text(json.dumps(d), encoding="utf-8")
    except OSError:
        pass


# ------------------------------------------------------------------ sync folder
SYNC_NAME = "sync-settings.json"
SYNC_DEFAULTS = {"folder": "", "auto_scan": True, "scan_minutes": 5, "include_model": True, "include_library": True}


def load_sync(data: Path) -> dict:
    out = dict(SYNC_DEFAULTS)
    raw = _read_json(Path(data) / SYNC_NAME)
    if isinstance(raw, dict):
        if isinstance(raw.get("folder"), str):
            out["folder"] = raw["folder"][:500]
        for k in ("auto_scan", "include_model", "include_library"):
            if isinstance(raw.get(k), bool):
                out[k] = raw[k]
        if isinstance(raw.get("scan_minutes"), int) and 1 <= raw["scan_minutes"] <= 120:
            out["scan_minutes"] = raw["scan_minutes"]
    return out


def check_sync_folder(folder: str, data: Path) -> Path:
    """Validate a chosen sync folder. Raises ValueError with a message for the user."""
    f = (folder or "").strip().strip('"')
    if not f:
        raise ValueError("Choose a folder.")
    p = Path(os.path.expandvars(os.path.expanduser(f)))
    if not p.is_absolute():
        raise ValueError("Use the full path of the folder (for example C:\\Users\\you\\OneDrive\\Phantom Voices).")
    if not p.is_dir():
        raise ValueError("That folder doesn't exist. Create it first (for example inside OneDrive or Dropbox).")
    rp, rd = p.resolve(), Path(data).resolve()
    if rp == rd or rd in rp.parents or rp in rd.parents:
        raise ValueError("The sync folder must be separate from the app's own data folder. Pick a folder inside OneDrive, Dropbox, iCloud Drive or Syncthing.")
    return p


def save_sync(data: Path, changes: dict) -> dict:
    cur = load_sync(data)
    if "folder" in changes:
        f = changes.get("folder") or ""
        cur["folder"] = str(check_sync_folder(f, data)) if f.strip() else ""
    for k in ("auto_scan", "include_model", "include_library"):
        if isinstance(changes.get(k), bool):
            cur[k] = changes[k]
    if isinstance(changes.get("scan_minutes"), int):
        cur["scan_minutes"] = max(1, min(120, changes["scan_minutes"]))
    _write_json(Path(data) / SYNC_NAME, cur)
    return cur


class SyncScanner:
    """Lists the .pvoice files in the sync folder and says which are new or newer than the local copy.
    Cheap: only the manifest of each file is read, and cached by (size, mtime)."""

    def __init__(self):
        self._cache: dict[str, tuple] = {}
        self._lock = threading.Lock()
        self.last: dict = {"at": 0, "items": [], "folder": "", "error": None}

    def scan(self, folder: str, data: Path, local_voices: list[dict], library=None) -> dict:
        out = {"at": time.time(), "items": [], "folder": folder or "", "error": None}
        if not folder:
            self.last = out
            return out
        p = Path(folder)
        if not p.is_dir():
            out["error"] = "The sync folder can't be found. Is the drive or cloud folder available?"
            self.last = out
            return out
        local = {m["id"]: m for m in local_voices}
        origin = {}
        for m in local_voices:   # imported copies that got a new id remember the original one
            oid = (m.get("imported") or {}).get("original_id")
            if oid:
                origin.setdefault(oid, m)
        try:
            files = sorted(x for x in p.iterdir() if x.is_file() and x.suffix.lower() == EXT)
        except OSError as e:
            out["error"] = f"The sync folder can't be read: {e}"
            self.last = out
            return out
        seen = set()
        with self._lock:
            for f in files[:500]:
                try:
                    st = f.stat()
                except OSError:
                    continue
                key = str(f)
                seen.add(key)
                hit = self._cache.get(key)
                if hit and hit[0] == (st.st_size, st.st_mtime):
                    man, err = hit[1], hit[2]
                else:
                    try:
                        man, err = read_manifest(f), None
                        man = {k: v for k, v in man.items() if k != "_listed"}
                    except BundleError as e:
                        man, err = None, str(e)
                    self._cache[key] = ((st.st_size, st.st_mtime), man, err)
                item = {"file": f.name, "bytes": st.st_size, "modified": st.st_mtime}
                if err:
                    item.update(status="invalid", error=err)
                    out["items"].append(item)
                    continue
                v = man["voice"]
                item.update(voice_id=v["id"], name=v["name"], exported_at=man.get("exported_at"),
                            exported_from=man.get("exported_from"), trained=bool(man.get("trained")),
                            app_version=man.get("app_version"), library_items=man.get("library_items", 0))
                m = local.get(v["id"]) or origin.get(v["id"])
                if m is None:
                    item["status"] = "new"
                else:
                    item["local_id"] = m["id"]
                    ls = local_state(data, m["id"], library) or {}
                    fp = man.get("fingerprint")
                    if fp and (fp == ls.get("fingerprint") or (fp == (ls.get("sync") or {}).get("fingerprint")
                                                and ls.get("changed", 0) <= ls.get("baseline", 0) + 5)):
                        item["status"] = "same"
                    elif parse_iso(man.get("exported_at")) > ls.get("changed", 0):
                        item["status"] = "newer"
                    else:
                        item["status"] = "older"
                out["items"].append(item)
            for k in list(self._cache):
                if k not in seen:
                    self._cache.pop(k, None)
        out["available"] = sum(1 for i in out["items"] if i["status"] in ("new", "newer"))
        self.last = out
        return out
