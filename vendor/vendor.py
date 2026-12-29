#!/usr/bin/env python3
"""Check or update the third-party code listed in vendored.toml.

    python3 vendor/vendor.py check           # offline; CI runs this
    python3 vendor/vendor.py update hnswlib  # needs curl and network access
    python3 vendor/vendor.py update armadillo --from armadillo-15.8.1.tar.xz

check   Reverses the local patches on a copy of the committed files and compares the
        result with the recorded hash of the upstream files. Any other edit fails.
        Also checks the [notices] of code that is reimplemented, not vendored: each
        notice file exists, and every file that uses the code names it.
update  Takes the files from the archive named in vendored.toml (or --from), applies the
        patches and replaces the committed files. Nothing is written if a patch does not
        apply, or if the upstream files do not match the recorded hash.

To upgrade a library: edit `version` and `archive` in vendored.toml, run update with
--accept to record the new hash, then review `git diff`. If a patch no longer applies,
redo it against the new version, or delete it if upstream has the fix.

Needs Python 3.11 and git. Building libactionet does not need this script.
"""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

VENDOR = Path(__file__).resolve().parent
ROOT = VENDOR.parent
CATALOG = VENDOR / "vendored.toml"
# Everything in these directories must be in the catalog.
VENDORED_DIRS = ("include/extern", "src/extern")


class VendorError(Exception):
    pass


def tree_hash(files):
    """Hash of {path relative to the repository: content}."""
    h = hashlib.sha256()
    for path in sorted(files):
        h.update(f"{path}\0{hashlib.sha256(files[path]).hexdigest()}\n".encode())
    return h.hexdigest()


def committed_files(lib):
    """The library's files as they are in the repository, patches included."""
    out = {}
    for dest in lib["files"]:
        path = ROOT / dest
        if dest.endswith("/"):
            for f in path.rglob("*"):
                if f.is_file() and f.name != ".DS_Store":
                    out[f.relative_to(ROOT).as_posix()] = f.read_bytes()
        elif path.is_file():
            out[dest] = path.read_bytes()
    return out


def apply_patches(name, lib, files, reverse=False):
    """`files` with the library's patches applied, or reversed. Context must match exactly."""
    patches = [VENDOR / "patches" / p for p in lib.get("patches", [])]
    if not patches:
        return files
    with tempfile.TemporaryDirectory() as tmp:
        for path, data in files.items():
            target = Path(tmp, path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        # Inside a work tree, git apply would silently skip files it does not track there.
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env["GIT_CEILING_DIRECTORIES"] = str(Path(tmp).resolve().parent)
        for patch in reversed(patches) if reverse else patches:
            cmd = ["git", "apply", "--whitespace=nowarn", *(["--reverse"] if reverse else []), str(patch)]
            run = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True)
            if run.returncode != 0:
                verb = "reverse" if reverse else "apply"
                raise VendorError(f"{name}: {patch.name} does not {verb}:\n{run.stderr.strip()}")
        return {p.relative_to(tmp).as_posix(): p.read_bytes() for p in Path(tmp).rglob("*") if p.is_file()}


def upstream_files(name, lib, source):
    """The library's files from its archive, without patches."""
    if not lib.get("archive"):
        raise VendorError(f"{name}: no upstream archive (see its note in {CATALOG.name})")
    with tempfile.TemporaryDirectory() as tmp:
        if source is None:
            source = Path(tmp, "archive")
            subprocess.run(["curl", "-fsSL", "-o", str(source), lib["archive"]], check=True)
        with tarfile.open(source) as tar:
            # Archives have one top-level directory.
            members = {m.name.split("/", 1)[1]: tar.extractfile(m).read()
                       for m in tar if m.isfile() and "/" in m.name}
    out = {}
    for dest, src in lib["files"].items():
        if dest.endswith("/"):
            found = {dest + p[len(src):]: data for p, data in members.items() if p.startswith(src)}
        else:
            found = {dest: members[src]} if src in members else {}
        if not found:
            raise VendorError(f"{name}: {src} is not in the archive")
        out.update(found)
    return out


def check_notices(notices):
    """Problems with the notices of reimplemented third-party code."""
    problems = []
    for name, notice in notices.items():
        path = ROOT / notice["file"]
        if not path.is_file() or not path.read_text().strip():
            problems.append(f"{name}: the notice {notice['file']} is missing or empty")
            continue
        for user in notice["used_by"]:
            if not (ROOT / user).is_file():
                problems.append(f"{name}: {user} (used_by) does not exist")
            elif notice["file"] not in (ROOT / user).read_text():
                problems.append(f"{name}: {user} does not name {notice['file']}")
        print(f"ok    {name} {notice['version']}, notice only ({len(notice['used_by'])} users)")
    listed = {notice["file"] for notice in notices.values()}
    for f in sorted((VENDOR / "notices").glob("*")):
        path = f.relative_to(ROOT).as_posix()
        if f.is_file() and f.name != ".DS_Store" and path not in listed:
            problems.append(f"{path} is not in {CATALOG.name}")
    return problems


def check(catalog, notices):
    problems = []
    for name, lib in catalog.items():
        if lib.get("unchecked"):
            print(f"skip  {name}: {lib['note']}")
            continue
        try:
            digest = tree_hash(apply_patches(name, lib, committed_files(lib), reverse=True))
            if digest != lib["sha256"]:
                raise VendorError(f"{name}: the files differ from {lib['version']} plus the listed patches "
                                  f"(hash {digest}, recorded {lib['sha256']})")
            print(f"ok    {name} {lib['version']}, {len(lib.get('patches', []))} patches")
        except VendorError as e:
            problems.append(str(e))

    known = {path for lib in catalog.values() for path in committed_files(lib)}
    for d in VENDORED_DIRS:
        for f in sorted((ROOT / d).rglob("*")):
            path = f.relative_to(ROOT).as_posix()
            if f.is_file() and f.name != ".DS_Store" and path not in known:
                problems.append(f"{path} is not in {CATALOG.name}")
    listed = {p for lib in catalog.values() for p in lib.get("patches", [])}
    for patch in sorted((VENDOR / "patches").rglob("*.patch")):
        path = patch.relative_to(VENDOR / "patches").as_posix()
        if path not in listed:
            problems.append(f"patches/{path} is not in {CATALOG.name}")
    problems += check_notices(notices)

    for p in problems:
        print(f"FAIL  {p}", file=sys.stderr)
    return 1 if problems else 0


def update(catalog, name, source, accept):
    if name not in catalog:
        raise VendorError(f"{name} is not in {CATALOG.name}")
    lib = catalog[name]
    upstream = upstream_files(name, lib, source)
    digest = tree_hash(upstream)
    if digest != lib["sha256"] and not accept:
        raise VendorError(f"{name}: the upstream files have hash {digest}, recorded {lib['sha256']}. "
                          "Pass --accept if this is a new version.")
    patched = apply_patches(name, lib, upstream)

    for dest in lib["files"]:
        if dest.endswith("/"):
            shutil.rmtree(ROOT / dest, ignore_errors=True)
    for path, data in patched.items():
        (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / path).write_bytes(data)
    if digest != lib["sha256"]:
        text, n = re.subn(rf'(^\[{re.escape(name)}\]\n(?:(?!\[).*\n)*?sha256 = ")[^"]*', rf"\g<1>{digest}",
                          CATALOG.read_text(), flags=re.M)
        if n != 1:
            raise VendorError(f"{name}: could not record the hash; set sha256 = \"{digest}\"")
        CATALOG.write_text(text)
    print(f"updated {name} to {lib['version']}: {len(patched)} files, {len(lib.get('patches', []))} patches")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="verify the committed files (offline)")
    up = sub.add_parser("update", help="replace a library's files with its upstream version plus patches")
    up.add_argument("library")
    up.add_argument("--from", dest="source", type=Path, help="local archive to use instead of downloading")
    up.add_argument("--accept", action="store_true", help="record the hash of a new upstream version")
    args = parser.parse_args()

    catalog = tomllib.loads(CATALOG.read_text())
    notices = catalog.pop("notices", {})
    try:
        if args.command == "check":
            return check(catalog, notices)
        update(catalog, args.library, args.source, args.accept)
    except (VendorError, subprocess.CalledProcessError) as e:
        print(f"FAIL  {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
