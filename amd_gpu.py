"""AMD GPU detection (Phantom Voices 1.4.3). Detection and messages only: there is no AMD backend yet.

AMD acceleration (ROCm on supported cards, a slower DirectML/CPU fallback on the rest) is planned for 1.5.0.
Until then an AMD card is shown in the device list as "not yet supported" and a notice explains that the app
runs on the CPU.

Windows: Win32_VideoController through PowerShell Get-CimInstance (wmic as a fallback), started with
CREATE_NO_WINDOW, cached for the session, and never raising. Linux: lspci, best effort.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading

CREATE_NO_WINDOW = 0x08000000
_cache: dict | None = None
_lock = threading.Lock()

# the planned support list for 1.5.0 (AMD's ROCm-on-Windows / ROCm list as of late 2026)
PLANNED = [
    ("rx9000", "Radeon RX 9000 series", re.compile(r"\bRX\s*9\d{3}", re.I)),
    ("rx7000", "Radeon RX 7000 series", re.compile(r"\bRX\s*7\d{3}", re.I)),
    ("pro_w7000", "Radeon Pro W7000 series", re.compile(r"\bW7\d{3}\b", re.I)),
    ("ryzen_ai", "Ryzen AI integrated graphics", re.compile(r"ryzen\s*ai|\bradeon\s*(?:\(tm\)\s*)?(?:8[0-9]0M|80[4-6]0S)\b", re.I)),
]

NOTICE = "AMD GPU detected ({name}). AMD acceleration is coming in 1.5.0; running on CPU for now."
OFF_LIST = "This card isn't on AMD's official ROCm list, so it will use a slower fallback (DirectML or CPU)."


def is_amd(name: str, vendor: str = "") -> bool:
    t = f"{name or ''} {vendor or ''}".lower()
    return "advanced micro devices" in t or "radeon" in t or re.search(r"\bamd\b", t) is not None or "ati technologies" in t


def classify(name: str) -> dict:
    """{"family", "family_label", "planned": bool, "messages": [...]} for an AMD card name."""
    n = re.sub(r"\s+", " ", str(name or "")).strip()
    for fam, label, rx in PLANNED:
        if rx.search(n):
            return {"name": n, "family": fam, "family_label": label, "planned": True,
                    "messages": [NOTICE.format(name=n or "AMD GPU")]}
    fam = "other"
    m = re.search(r"\bRX\s*(\d)\d{3}", n, re.I)
    if m:
        fam = f"rx{m.group(1)}000"
    elif re.search(r"vega|fury|\bR[579]\s", n, re.I):
        fam = "gcn"
    elif re.search(r"radeon\s*(\(tm\)\s*)?(graphics|\d{3}M)\b", n, re.I):
        fam = "igpu"
    return {"name": n, "family": fam, "family_label": None, "planned": False,
            "messages": [NOTICE.format(name=n or "AMD GPU"), OFF_LIST]}


def _parse_cim_json(text: str) -> list[dict]:
    try:
        d = json.loads(text or "[]")
    except ValueError:
        return []
    if isinstance(d, dict):
        d = [d]
    out = []
    for x in d if isinstance(d, list) else []:
        if isinstance(x, dict) and x.get("Name"):
            out.append({"name": str(x.get("Name")).strip(), "vendor": str(x.get("AdapterCompatibility") or "").strip(),
                        "driver": str(x.get("DriverVersion") or "").strip()})
    return out


def _parse_wmic_csv(text: str) -> list[dict]:
    rows = [r for r in (text or "").splitlines() if r.strip()]
    if not rows:
        return []
    head = [h.strip().lower() for h in rows[0].split(",")]
    out = []
    for r in rows[1:]:
        cols = [c.strip() for c in r.split(",")]
        rec = dict(zip(head, cols))
        if rec.get("name"):
            out.append({"name": rec["name"], "vendor": rec.get("adaptercompatibility", ""), "driver": rec.get("driverversion", "")})
    return out


def _parse_lspci(text: str) -> list[dict]:
    out = []
    for line in (text or "").splitlines():
        if re.search(r"VGA|3D|Display", line) and is_amd(line):
            out.append({"name": line.split(":", 2)[-1].strip(), "vendor": "AMD", "driver": ""})
    return out


def detect(runner=None, platform: str | None = None) -> dict:
    """{"cards": [{name, vendor, driver, ...classify}], "error"}. Never raises."""
    platform = platform or sys.platform
    run = runner or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=20,
                                                **({"creationflags": CREATE_NO_WINDOW} if os.name == "nt" else {})))
    adapters: list[dict] = []
    err = None
    try:
        if platform.startswith("win"):
            try:
                r = run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                         "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterCompatibility,DriverVersion | ConvertTo-Json -Compress"])
                adapters = _parse_cim_json(r.stdout) if r.returncode == 0 else []
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
            if not adapters:
                try:
                    r = run(["wmic", "path", "win32_VideoController", "get", "Name,AdapterCompatibility,DriverVersion", "/format:csv"])
                    adapters = _parse_wmic_csv(r.stdout) if r.returncode == 0 else []
                except Exception as e:  # noqa: BLE001
                    err = err or f"{type(e).__name__}: {e}"
        elif platform.startswith("linux"):
            try:
                r = run(["lspci"])
                adapters = _parse_lspci(r.stdout) if r.returncode == 0 else []
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    cards = [{**a, **classify(a["name"])} for a in adapters if is_amd(a["name"], a.get("vendor", ""))]
    return {"cards": cards, "error": None if cards else err}


def cached(runner=None, platform: str | None = None, refresh: bool = False) -> dict:
    global _cache
    with _lock:
        if _cache is None or refresh:
            _cache = detect(runner, platform)
        return _cache


def notice(amd: dict | None, cuda_present: bool) -> dict | None:
    """The non-blocking notice to show, or None (no AMD card, or an NVIDIA card is doing the work)."""
    cards = (amd or {}).get("cards") or []
    if not cards or cuda_present:
        return None
    c = cards[0]
    return {"name": c["name"], "planned": c["planned"], "messages": c["messages"], "text": " ".join(c["messages"])}


def device_entries(amd: dict | None) -> list[dict]:
    """Device-picker rows for AMD cards: listed, but not selectable yet."""
    out = []
    for i, c in enumerate((amd or {}).get("cards") or []):
        out.append({"id": f"amd:{i}", "label": f"{c['name']} - not yet supported (AMD support in 1.5.0)", "disabled": True,
                    "amd": True, "planned": c["planned"]})
    return out
