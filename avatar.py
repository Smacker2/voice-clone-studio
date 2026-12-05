"""Voice pictures (1.4.6): a custom picture for each voice, shown as its avatar.

Accepted: JPEG, PNG, WebP, recognised by their actual bytes (the file name and the browser's content type are
not trusted), at most MAX_UPLOAD_BYTES. With Pillow (already installed with the app's audio stack) the picture
is decoded, rotated upright from its EXIF tag, centre-cropped to a square and scaled to SIZE px, then saved
fresh (PNG when it has transparency, else JPEG), so whatever else was in the file (metadata, trailing data) is
dropped. Without Pillow the original bytes are kept, up to MAX_RAW_BYTES.

Stored as voices/<id>/avatar.<jpg|png|webp>; meta.json gets {"avatar": {"file": ..., "updated": ...}}.
"""
from __future__ import annotations

import io
import time
from pathlib import Path

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_RAW_BYTES = 2 * 1024 * 1024        # kept as-is only when Pillow is missing
MAX_PIXELS = 40_000_000                # decompression-bomb guard (e.g. 8000 x 5000)
SIZE = 512
AVATAR_FILES = ("avatar.jpg", "avatar.png", "avatar.webp")
MEDIA_TYPES = {"jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}
EXT = {"jpeg": "jpg", "png": "png", "webp": "webp"}


class AvatarError(ValueError):
    """Shown to the user."""


def sniff(data: bytes) -> str | None:
    """'jpeg' | 'png' | 'webp' from the file's magic bytes, else None."""
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def have_pillow() -> bool:
    try:
        import PIL.Image  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def process(data: bytes, size: int = SIZE, use_pillow: bool | None = None) -> tuple[bytes, str]:
    """Validate and normalise one uploaded picture. Returns (bytes, kind) with kind in jpeg/png/webp."""
    if not data:
        raise AvatarError("The picture is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise AvatarError(f"The picture is too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
    kind = sniff(data)
    if kind is None:
        raise AvatarError("That file is not a JPEG, PNG or WebP picture.")
    if use_pillow is None:
        use_pillow = have_pillow()
    if not use_pillow:
        if len(data) > MAX_RAW_BYTES:
            raise AvatarError(f"Pictures larger than {MAX_RAW_BYTES // (1024 * 1024)} MB can't be resized on this "
                              "computer; please pick a smaller one.")
        return data, kind
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        im = Image.open(io.BytesIO(data))
        fmt = (im.format or "").lower()
        if {"jpeg": "jpeg", "mpo": "jpeg", "png": "png", "webp": "webp"}.get(fmt) != kind:
            raise AvatarError("The picture's contents do not match its type.")
        if im.width * im.height > MAX_PIXELS:
            raise AvatarError("The picture has too many pixels.")
        im.load()
        try:
            im = ImageOps.exif_transpose(im)
        except Exception:  # noqa: BLE001  (a broken EXIF block is not worth refusing the picture)
            pass
        im = ImageOps.fit(im.convert("RGBA"), (size, size), method=Image.LANCZOS, centering=(0.5, 0.5))
    except AvatarError:
        raise
    except Exception as e:  # noqa: BLE001  (truncated / corrupt / bomb)
        raise AvatarError(f"The picture could not be read ({type(e).__name__}).") from None
    out = io.BytesIO()
    alpha = im.getchannel("A")
    if alpha.getextrema()[0] < 255:
        im.save(out, format="PNG", optimize=True)
        return out.getvalue(), "png"
    im.convert("RGB").save(out, format="JPEG", quality=88, optimize=True)
    return out.getvalue(), "jpeg"


def current(vdir: Path) -> Path | None:
    for f in AVATAR_FILES:
        p = Path(vdir) / f
        if p.is_file():
            return p
    return None


def remove(vdir: Path) -> bool:
    gone = False
    for f in AVATAR_FILES:
        p = Path(vdir) / f
        if p.exists():
            p.unlink()
            gone = True
    return gone


def save(vdir: Path, data: bytes, kind: str) -> dict:
    """Write the (already processed) picture atomically, replacing any earlier one. Returns the meta entry."""
    vdir = Path(vdir)
    name = f"avatar.{EXT[kind]}"
    tmp = vdir / (name + ".tmp")
    tmp.write_bytes(data)
    for f in AVATAR_FILES:
        if f != name and (vdir / f).exists():
            (vdir / f).unlink()
    tmp.replace(vdir / name)
    return {"file": name, "updated": int(time.time() * 1000)}


def media_type(path: Path) -> str:
    ext = Path(path).suffix.lower().lstrip(".")
    return {"jpg": "image/jpeg", "png": "image/png", "webp": "image/webp"}.get(ext, "application/octet-stream")


def valid_file(path: Path) -> bool:
    """For imports: the file's bytes are a picture of the type its name says, within the size limit."""
    try:
        p = Path(path)
        if p.name not in AVATAR_FILES or p.stat().st_size > MAX_UPLOAD_BYTES:
            return False
        kind = sniff(p.read_bytes()[:16])
        return kind is not None and EXT[kind] == p.suffix.lstrip(".")
    except OSError:
        return False
