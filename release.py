#!/usr/bin/env python3
"""Release tooling for Phantom Voices.

Run from the project directory (the GitHub repo root is this same folder,
without venv/, data/, or models/). Bumps version.txt and writes manifest.json
with sha256 of every shippable file, ready to commit and push to
https://github.com/<owner>/<repo> (default owner/repo come from update_config.json).

Usage:
  python release.py                     bump patch (1.1.0 -> 1.1.1)
  python release.py --minor | --major
  python release.py --set 1.2.0
  python release.py --no-bump           regenerate manifest only
  python release.py --notes "What changed in this release."
  python release.py --owner NAME --repo REPO   also write update_config.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import updater

ROOT = Path(__file__).resolve().parent


def _bump(ver: str, which: str) -> str:
    parts = list(updater.parse_version(ver))
    while len(parts) < 3:
        parts.append(0)
    if which == "major":
        parts = [parts[0] + 1, 0, 0]
    elif which == "minor":
        parts = [parts[0], parts[1] + 1, 0]
    else:
        parts = [parts[0], parts[1], parts[2] + 1]
    return ".".join(str(p) for p in parts)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Bump the Phantom Voices version and write manifest.json")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--major", action="store_true")
    g.add_argument("--minor", action="store_true")
    g.add_argument("--set", dest="set_version", metavar="X.Y.Z")
    g.add_argument("--no-bump", action="store_true", help="regenerate manifest.json at the current version")
    p.add_argument("--notes", default="", help="release notes shown in the in-app update banner")
    p.add_argument("--owner", help="GitHub owner (writes update_config.json)")
    p.add_argument("--repo", help="GitHub repo name (writes update_config.json)")
    p.add_argument("--branch", help="GitHub branch (default: main)")
    args = p.parse_args(argv)

    current = updater.read_version(ROOT)
    if args.set_version:
        new = args.set_version.strip()
        updater.parse_version(new)
    elif args.no_bump:
        new = current
    elif args.major:
        new = _bump(current, "major")
    elif args.minor:
        new = _bump(current, "minor")
    else:
        new = _bump(current, "patch")

    if args.owner or args.repo or args.branch:
        cfg = updater.load_config(ROOT)
        if args.owner:
            cfg["owner"] = args.owner.strip()
        if args.repo:
            cfg["repo"] = args.repo.strip()
        if args.branch:
            cfg["branch"] = args.branch.strip() or "main"
        (ROOT / updater.CONFIG_NAME).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {updater.CONFIG_NAME}: {cfg['owner']}/{cfg['repo']} ({cfg['branch']})")

    (ROOT / updater.VERSION_NAME).write_text(new + "\n", encoding="utf-8")
    # Also keep the Inno installer version in sync when we can.
    iss = ROOT / "installer.iss"
    if iss.exists():
        text = iss.read_text(encoding="utf-8")
        import re
        text2 = re.sub(r'(#define AppVersion )"[\d.]+"', rf'\g<1>"{new}"', text, count=1)
        if text2 != text:
            iss.write_text(text2, encoding="utf-8")
            print(f"Updated installer.iss AppVersion to {new}")

    notes = args.notes.strip() or f"Phantom Voices {new}"
    manifest = updater.build_manifest(ROOT, new, notes)
    dest = ROOT / "manifest.json"
    dest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Version {current} -> {new}")
    print(f"Wrote manifest.json with {len(manifest['files'])} files")
    cfg = updater.load_config(ROOT)
    if updater.is_configured(ROOT) and not (os.environ.get("UPDATE_BASE_URL") or "").strip():
        print(
            f"Commit and push these files to https://github.com/{cfg['owner']}/{cfg['repo']} "
            f"(branch {cfg['branch']}) so the app can see the update."
        )
    else:
        print("Set owner/repo in update_config.json (or pass --owner/--repo) before publishing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
