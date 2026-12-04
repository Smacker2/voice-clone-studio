"""Library (1.4.2): every long recording, YouTube clip and training clip is filed here, linked to its voice.

Layout (under the data folder, which the auto-updater never touches):
  data/library/index.json            the catalogue (one record per item)
  data/library/<voice-slug>/<id>.wav stored audio: mono 22.05 kHz PCM_16 WAV
Items whose audio already lives elsewhere (an existing voice's sample, data/voices/<id>/ref.wav) are filed with
"external": true and a path relative to the data folder; they use no extra disk space and are never deleted
from the Library (delete the voice instead).

Roles: "source" (the full original behind a 30 s sample), "clip" (extra audio added for training),
"sample" (a voice's own sample, shown as its own item for voices made before 1.4.2).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

SR = 22050
SAMPLE_S = 30.0
MIN_SAMPLE_S = 2.0
ROLES = ("source", "clip", "sample")
ID_RE = re.compile(r"^[0-9a-z]{6,16}$")


def slugify(name: str, fallback: str = "voice") -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")
    return (s[:40].strip("-") or fallback)


def safe_filename(name: str, fallback: str = "clip") -> str:
    s = re.sub(r"[^A-Za-z0-9._ -]+", "_", (name or "")).strip(" .")
    return s[:80] or fallback


def pcm_sha1(path: Path) -> str | None:
    """Hash of the audio samples (not the file bytes), so the same clip added twice is recognised."""
    try:
        import soundfile as sf
        h = hashlib.sha1()
        with sf.SoundFile(str(path)) as f:
            h.update(f"{f.samplerate}:{f.channels}".encode())
            while True:
                blk = f.read(1 << 18, dtype="int16", always_2d=True)
                if not len(blk):
                    break
                h.update(blk.tobytes())
        return h.hexdigest()
    except Exception:  # noqa: BLE001
        return None


def _duration(path: Path) -> float:
    import soundfile as sf
    return float(sf.info(str(path)).duration)


class Library:
    def __init__(self, data: Path):
        self.data = Path(data)
        self.root = self.data / "library"
        self.index = self.root / "index.json"
        self._lock = threading.RLock()
        self._db: dict | None = None

    # ---- storage
    def _load(self) -> dict:
        with self._lock:
            if self._db is None:
                db = {}
                try:
                    db = json.loads(self.index.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
                if not isinstance(db, dict):
                    db = {}
                db.setdefault("version", 1)
                db.setdefault("voices", {})
                if not isinstance(db.get("items"), list):
                    db["items"] = []
                self._db = db
            return self._db

    def _save(self) -> None:
        with self._lock:
            db = self._load()
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                tmp = self.index.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(db, indent=1), encoding="utf-8")
                os.replace(tmp, self.index)
            except OSError:
                pass

    def abs_path(self, item: dict) -> Path:
        """Where the item's audio lives. Always inside the data folder (a hand-edited index cannot point elsewhere)."""
        rel = str(item.get("file") or "").replace("\\", "/")
        parts = [p for p in rel.split("/") if p not in ("", ".")]
        if not parts or ".." in parts:
            return self.root / "_invalid_"
        base = self.data if item.get("external") else self.root
        return base.joinpath(*parts)

    # ---- voices / slugs
    def voice_slug(self, vid: str, name: str | None = None) -> str:
        with self._lock:
            db = self._load()
            rec = db["voices"].get(vid)
            if rec:
                if name and rec.get("name") != name:
                    rec["name"] = name
                    self._save()
                return rec["slug"]
            slug = slugify(name or "", "voice")
            used = {r["slug"] for r in db["voices"].values()}
            if slug in used:
                slug = f"{slug}-{vid[:4]}"
            n = 2
            while slug in used:
                slug = f"{slugify(name or '', 'voice')}-{vid[:4]}-{n}"
                n += 1
            db["voices"][vid] = {"slug": slug, "name": name or vid}
            self._save()
            return slug

    def voice_name(self, vid: str) -> str | None:
        rec = self._load()["voices"].get(vid)
        return rec.get("name") if rec else None

    # ---- items
    def _public(self, it: dict) -> dict:
        p = self.abs_path(it)
        try:
            size = p.stat().st_size
            exists = True
        except OSError:
            size, exists = 0, False
        out = dict(it)
        out.pop("file", None)
        out["size"] = size if not it.get("external") else it.get("size", size)
        out["disk_bytes"] = 0 if it.get("external") else size
        out["exists"] = exists
        return out

    def get(self, iid: str) -> dict | None:
        with self._lock:
            for it in self._load()["items"]:
                if it.get("id") == iid:
                    return it
        return None

    def items(self, voice: str | None = None, role: str | None = None) -> list[dict]:
        with self._lock:
            out = [it for it in self._load()["items"]
                   if (voice is None or it.get("voice") == voice) and (role is None or it.get("role") == role)]
        out.sort(key=lambda i: (i.get("added") or "", i.get("id") or ""))
        return out

    def public_items(self, **kw) -> list[dict]:
        return [self._public(i) for i in self.items(**kw)]

    def _new_id(self) -> str:
        return uuid.uuid4().hex[:10]

    def add_file(self, wav: Path, *, voice: str, voice_name: str, role: str, kind: str, original: str | None = None,
                 url: str | None = None, window: dict | None = None, name: str | None = None, train: bool = True,
                 note: str = "", extra: dict | None = None, move: bool = True, dedupe: bool = True) -> tuple[dict, bool]:
        """File an audio WAV (already 22.05 kHz mono) for a voice. Returns (item, created). With dedupe, the same
        audio already filed for this voice returns the existing item and created=False."""
        if role not in ROLES:
            raise ValueError("bad role")
        wav = Path(wav)
        sha = pcm_sha1(wav)
        with self._lock:
            if dedupe and sha:
                for it in self.items(voice=voice):
                    if it.get("sha1") == sha and it.get("role") != "sample":
                        if move:
                            wav.unlink(missing_ok=True)
                        return it, False
            slug = self.voice_slug(voice, voice_name)
            iid = self._new_id()
            d = self.root / slug
            d.mkdir(parents=True, exist_ok=True)
            dest = d / f"{iid}.wav"
            if move:
                shutil.move(str(wav), str(dest))
            else:
                shutil.copy2(str(wav), str(dest))
            it = {"id": iid, "voice": voice, "role": role, "kind": kind, "file": f"{slug}/{iid}.wav", "external": False,
                  "original": original or "", "url": url or None, "duration": round(_duration(dest), 2),
                  "added": datetime.now(timezone.utc).isoformat(timespec="seconds"), "size": dest.stat().st_size,
                  "window": window, "name": (name or original or role)[:100], "note": (note or "")[:1000],
                  "train": bool(train), "sha1": sha}
            if extra:
                it.update({k: v for k, v in extra.items() if k not in it})
            self._load()["items"].append(it)
            self._save()
            return it, True

    def import_items(self, voice: str, voice_name: str, records: list, src_dir: Path) -> tuple[dict, int]:
        """1.4.3 Import voice: file a bundle's Library records (and their WAVs from src_dir) under a voice.
        Keeps each item's id unless it is already taken here. Returns ({old id: new id}, count)."""
        id_map: dict = {}
        n = 0
        src_dir = Path(src_dir)
        with self._lock:
            slug = self.voice_slug(voice, voice_name)
            d = self.root / slug
            d.mkdir(parents=True, exist_ok=True)
            taken = {it.get("id") for it in self._load()["items"]}
            for r in records or []:
                if not isinstance(r, dict):
                    continue
                old = str(r.get("id") or "")
                fname = str(r.get("file") or "")
                if not ID_RE.match(old) or fname != f"{old}.wav":
                    continue
                src = src_dir / fname
                if not src.is_file():
                    continue
                iid = old if old not in taken else self._new_id()
                dest = d / f"{iid}.wav"
                shutil.move(str(src), str(dest))
                role = r.get("role") if r.get("role") in ("source", "clip") else "clip"
                it = {"id": iid, "voice": voice, "role": role, "kind": str(r.get("kind") or role)[:40], "file": f"{slug}/{iid}.wav",
                      "external": False, "original": str(r.get("original") or "")[:200], "url": r.get("url") if isinstance(r.get("url"), str) else None,
                      "duration": round(float(r.get("duration") or 0) or _duration(dest), 2),
                      "added": str(r.get("added") or datetime.now(timezone.utc).isoformat(timespec="seconds"))[:40],
                      "size": dest.stat().st_size, "window": r.get("window") if isinstance(r.get("window"), dict) else None,
                      "name": str(r.get("name") or role)[:100], "note": str(r.get("note") or "")[:1000],
                      "train": bool(r.get("train", True)), "sha1": r.get("sha1") if isinstance(r.get("sha1"), str) else None}
                for k in ("offset",):
                    if k in r:
                        it[k] = r[k]
                self._load()["items"].append(it)
                taken.add(iid)
                id_map[old] = iid
                n += 1
            self._save()
        return id_map, n

    def reload(self) -> None:
        """Forget the cached index (re-read from disk on next use)."""
        with self._lock:
            self._db = None

    def add_external_sample(self, voice: str, voice_name: str, ref: Path, meta: dict | None = None) -> dict:
        """File an existing voice's own sample (ref.wav) as its own item, without copying it."""
        ref = Path(ref)
        meta = meta or {}
        with self._lock:
            for it in self.items(voice=voice, role="sample"):
                return it
            self.voice_slug(voice, voice_name)
            try:
                rel = ref.relative_to(self.data).as_posix()
            except ValueError:
                rel = f"voices/{voice}/ref.wav"
            it = {"id": self._new_id(), "voice": voice, "role": "sample", "kind": meta.get("source") or "sample",
                  "file": rel, "external": True, "original": "", "url": None,
                  "duration": round(_duration(ref), 2), "added": meta.get("created") or datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "size": ref.stat().st_size, "window": None, "name": "Voice sample", "note": "",
                  "train": False, "sha1": None}
            self._load()["items"].append(it)
            self._save()
            return it

    def update(self, iid: str, **fields) -> dict | None:
        allowed = {"name", "note", "train", "voice", "window", "duration"}
        with self._lock:
            it = self.get(iid)
            if not it:
                return None
            for k, v in fields.items():
                if k not in allowed or v is None and k not in ("window",):
                    continue
                if k == "name":
                    v = str(v).strip()[:100] or it.get("name")
                if k == "note":
                    v = str(v)[:1000]
                if k == "train":
                    v = bool(v)
                it[k] = v
            self._save()
            return it

    def move(self, iid: str, new_voice: str, new_voice_name: str) -> dict | None:
        """Re-file an item under another voice (the file moves to that voice's folder)."""
        with self._lock:
            it = self.get(iid)
            if not it:
                return None
            if it["voice"] == new_voice:
                return it
            if it.get("external"):
                raise ValueError("A voice's own sample can't be moved. Use it as a source instead.")
            slug = self.voice_slug(new_voice, new_voice_name)
            src = self.abs_path(it)
            d = self.root / slug
            d.mkdir(parents=True, exist_ok=True)
            dest = d / f"{it['id']}.wav"
            if src.exists():
                shutil.move(str(src), str(dest))
            it["file"] = f"{slug}/{it['id']}.wav"
            it["voice"] = new_voice
            if it.get("role") == "source":
                it["role"] = "clip"  # it is no longer the source behind this voice's sample
                it["window"] = None
            self._save()
            return it

    def delete(self, iid: str) -> bool:
        """Remove an item and its stored audio. External items (a voice's sample) are only un-filed, never deleted."""
        with self._lock:
            db = self._load()
            for i, it in enumerate(db["items"]):
                if it.get("id") == iid:
                    if not it.get("external"):
                        p = self.abs_path(it)
                        try:
                            if p.is_file() and self.root in p.parents:
                                p.unlink()
                        except OSError:
                            pass
                    db["items"].pop(i)
                    self._save()
                    return True
        return False

    def delete_voice_items(self, voice: str) -> int:
        """Delete every stored item of a voice (its own sample item is only un-filed) and its library folder."""
        n = 0
        for it in self.items(voice=voice):
            if self.delete(it["id"]):
                n += 1 if not it.get("external") else 0
        with self._lock:
            rec = self._load()["voices"].pop(voice, None)
            if rec:
                d = self.root / rec["slug"]
                try:
                    d.rmdir()  # only when empty
                except OSError:
                    pass
            self._save()
        return n

    def drop_external(self, voice: str) -> None:
        """The voice itself was deleted: its sample item no longer exists."""
        with self._lock:
            db = self._load()
            before = len(db["items"])
            db["items"] = [x for x in db["items"] if not (x.get("voice") == voice and x.get("external"))]
            if len(db["items"]) != before:
                self._save()

    # ---- totals
    def usage(self) -> dict:
        items = self.public_items()
        by_voice: dict[str, dict] = {}
        for it in items:
            b = by_voice.setdefault(it["voice"], {"bytes": 0, "seconds": 0.0, "count": 0})
            b["bytes"] += it["disk_bytes"]
            b["seconds"] += it.get("duration") or 0
            b["count"] += 1
        total = sum(i["disk_bytes"] for i in items)
        try:
            free = shutil.disk_usage(self.data).free
        except OSError:
            free = None
        return {"bytes": total, "seconds": round(sum(i.get("duration") or 0 for i in items), 1), "count": len(items),
                "by_voice": by_voice, "disk_free": free}

    # ---- window cutting
    def cut_window(self, iid: str, start: float, length: float = SAMPLE_S) -> tuple:
        """The [start, start+length] part of an item's audio as (float32 mono array, sr, real_start, real_end)."""
        import soundfile as sf
        it = self.get(iid)
        if not it:
            raise KeyError(iid)
        p = self.abs_path(it)
        with sf.SoundFile(str(p)) as f:
            sr = f.samplerate
            total = len(f) / sr
            start = max(0.0, min(float(start), max(0.0, total - MIN_SAMPLE_S)))
            f.seek(int(start * sr))
            y = f.read(int(length * sr), dtype="float32", always_2d=True).mean(axis=1)
        return y, sr, start, start + len(y) / sr

    # ---- migration of pre-1.4.2 data
    def migrate(self, voices: list[dict], voices_dir: Path, training_root: Path) -> dict:
        """Existing voices keep working: file each voice's own sample as an item (unless a stored source is linked) and
        move clips added with '+ Add clips' (data/training/<voice>/clips) into the library. Safe to run again."""
        made = moved = 0
        for m in voices:
            vid = m.get("id")
            ref = Path(voices_dir) / vid / "ref.wav"
            if not ref.exists():
                continue
            self.voice_slug(vid, m.get("name"))
            if not self.items(voice=vid, role="sample") and not m.get("source_item"):
                try:
                    self.add_external_sample(vid, m.get("name") or vid, ref, m)
                    made += 1
                except Exception:  # noqa: BLE001
                    pass
            cdir = Path(training_root) / vid / "clips"
            if cdir.is_dir():
                for p in sorted(cdir.glob("*.wav"), key=lambda q: q.parts):
                    nm = p.stem
                    try:
                        nm = json.loads(p.with_suffix(".json").read_text(encoding="utf-8")).get("name") or nm
                    except (OSError, ValueError):
                        pass
                    try:
                        it, created = self.add_file(p, voice=vid, voice_name=m.get("name") or vid, role="clip", kind="clip",
                                                    original=nm, name=nm, train=True, move=True)
                        p.with_suffix(".json").unlink(missing_ok=True)
                        moved += 1 if created else 0
                    except Exception:  # noqa: BLE001
                        pass
        return {"samples": made, "clips_moved": moved}
