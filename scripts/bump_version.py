#!/usr/bin/env python3
"""SemVer version consistency checker and release bump helper for Antigravity ACP Gateway."""

from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import re
import sys
import tomllib

SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$")
AGY_VER_RE = re.compile(r"^\d+\.\d+\.\d+$")
INIT_VER_RE = re.compile(r'^(?P<prefix>__version__\s*=\s*")(?P<ver>[^"]+)(?P<suffix>")$', re.MULTILINE)
PROJECT_VER_LINE_RE = re.compile(r'^(?P<prefix>version\s*=\s*")(?P<ver>[^"]+)(?P<suffix>")$')


def read_versions(root: pathlib.Path) -> tuple[str, str]:
    init_text = (root / "agw_acp" / "__init__.py").read_text(encoding="utf-8")
    m = INIT_VER_RE.search(init_text)
    if not m:
        raise ValueError("Could not locate __version__ in agw_acp/__init__.py")
    init_ver = m.group("ver")

    pyproject_data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    proj_ver = str((pyproject_data.get("project") or {}).get("version") or "").strip()
    if not proj_ver:
        raise ValueError("Could not locate [project].version in pyproject.toml")
    return init_ver, proj_ver


def update_pyproject_version(pyproject_path: pathlib.Path, new_ver: str) -> None:
    lines = pyproject_path.read_text(encoding="utf-8").splitlines(keepends=True)
    in_project = False
    replaced = False
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_project = stripped == "[project]"
        elif in_project and not replaced:
            m = PROJECT_VER_LINE_RE.match(stripped)
            if m:
                newline = "\n" if line.endswith("\n") else ""
                indent = line[: len(line) - len(line.lstrip())]
                out.append(f'{indent}{m.group("prefix")}{new_ver}{m.group("suffix")}{newline}')
                replaced = True
                continue
        out.append(line)
    if not replaced:
        raise ValueError("Could not replace [project].version in pyproject.toml")
    pyproject_path.write_text("".join(out), encoding="utf-8", newline="\n")


def update_changelog(changelog_path: pathlib.Path, prev_ver: str, new_ver: str) -> None:
    if not changelog_path.is_file():
        return
    txt = changelog_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    today = dt.date.today().isoformat()
    header = f"## [{new_ver}] - {today}"
    if f"## [{new_ver}]" in txt:
        return
    anchor = "## [Unreleased]"
    if anchor in txt:
        replacement = f"{anchor}\n\n{header}\n\n### Changed\n- Release `v{new_ver}`."
        txt = txt.replace(anchor, replacement, 1)
    # Update comparison links if present
    unrel_re = re.compile(
        r"^(\[Unreleased\]:\s*)(https://github\.com/[^/\s]+/[^/\s]+/compare/)v[0-9A-Za-z._-]+?(\.\.\.HEAD)$",
        re.MULTILINE,
    )
    m_unrel = unrel_re.search(txt)
    if m_unrel:
        base_cmp = m_unrel.group(2)
        txt = unrel_re.sub(rf"\g<1>\g<2>v{new_ver}\g<3>", txt, count=1)
        new_link = f"[{new_ver}]: {base_cmp}v{prev_ver}...v{new_ver}"
        if f"[{new_ver}]:" not in txt:
            txt = re.sub(
                r"(^\[Unreleased\]:.*$)",
                rf"\1\n{new_link}",
                txt,
                count=1,
                flags=re.MULTILINE,
            )
    changelog_path.write_text(txt, encoding="utf-8", newline="\n")


def update_agy_version(root: pathlib.Path, agy_ver: str) -> list[str]:
    changed: list[str] = []
    targets = [
        (root / "Dockerfile", r"^(ARG AGY_VERSION=)\S+$", rf"\g<1>{agy_ver}"),
        (root / "docker-compose.yml", r'^(\s*AGY_VERSION:\s*"\$\{AGY_VERSION:-)[^}]+(\}")$', rf"\g<1>{agy_ver}\g<2>"),
        (root / ".env.example", r"^(#\s*AGY_VERSION=)\S+$", rf"\g<1>{agy_ver}"),
    ]
    for path, pattern, repl in targets:
        if not path.is_file():
            continue
        old = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        new, n = re.subn(pattern, repl, old, flags=re.MULTILINE)
        if n > 0 and new != old:
            path.write_text(new, encoding="utf-8", newline="\n")
            changed.append(path.relative_to(root).as_posix())
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description="Check or bump Antigravity ACP Gateway SemVer version.")
    parser.add_argument("new_version", nargs="?", help="New SemVer version (e.g. 0.2.1 or v0.2.1)")
    parser.add_argument("--check", action="store_true", help="Verify version consistency across files")
    parser.add_argument("--tag", default="", help="Optional git tag (vX.Y.Z) to verify against code version")
    parser.add_argument("--agy", default="", help="Optional official agy CLI version (e.g. 1.5.27) to update Docker build args")
    parser.add_argument("--root", default="", help="Override repository root path (for isolated tests)")
    args = parser.parse_args()

    root = pathlib.Path(args.root).resolve() if args.root else pathlib.Path(__file__).resolve().parent.parent
    init_ver, proj_ver = read_versions(root)

    if args.check or (not args.new_version and not args.agy):
        if not SEMVER_RE.match(init_ver):
            print(f"ERROR: agw_acp/__init__.py version is not valid SemVer: {init_ver!r}", file=sys.stderr)
            return 1
        if init_ver != proj_ver:
            print(f"ERROR: version mismatch: agw_acp/__init__.py={init_ver!r} != pyproject.toml={proj_ver!r}", file=sys.stderr)
            return 1
        if args.tag:
            expected_tag = f"v{init_ver}"
            if args.tag != expected_tag:
                print(f"ERROR: tag {args.tag!r} does not match expected {expected_tag!r}", file=sys.stderr)
                return 1
        print(f"OK: version={init_ver}" + (f" tag={args.tag}" if args.tag else ""))
        return 0

    if not args.new_version and args.agy:
        agy_ver = args.agy.strip()
        if not AGY_VER_RE.match(agy_ver):
            print(f"ERROR: invalid --agy version: {args.agy!r}", file=sys.stderr)
            return 1
        agy_changed = update_agy_version(root, agy_ver)
        print(f"Updated default AGY_VERSION={agy_ver} in: {', '.join(agy_changed) if agy_changed else '(no changes)'}")
        return 0

    new_ver = args.new_version.strip().lstrip("vV")
    if not SEMVER_RE.match(new_ver):
        print(f"ERROR: invalid SemVer version: {args.new_version!r}", file=sys.stderr)
        return 1
    if args.agy and not AGY_VER_RE.match(args.agy.strip()):
        print(f"ERROR: invalid --agy version: {args.agy!r}", file=sys.stderr)
        return 1

    # Update agw_acp/__init__.py
    init_path = root / "agw_acp" / "__init__.py"
    init_text = init_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    init_new, n = INIT_VER_RE.subn(rf"\g<1>{new_ver}\g<3>", init_text, count=1)
    if n != 1:
        print("ERROR: failed to update agw_acp/__init__.py", file=sys.stderr)
        return 1
    init_path.write_text(init_new, encoding="utf-8", newline="\n")

    # Update pyproject.toml
    update_pyproject_version(root / "pyproject.toml", new_ver)

    # Scaffold CHANGELOG.md
    update_changelog(root / "CHANGELOG.md", init_ver, new_ver)

    agy_changed: list[str] = []
    if args.agy:
        agy_changed = update_agy_version(root, args.agy.strip())

    print(f"Bumped version: {init_ver} -> {new_ver}")
    if agy_changed:
        print(f"Updated default AGY_VERSION={args.agy.strip()} in: {', '.join(agy_changed)}")
    print("\nNext steps:")
    print("  1. Review CHANGELOG.md and fill in release notes.")
    print(f'  2. git add -A && git commit -m "chore(release): v{new_ver}"')
    print(f'  3. git tag -a v{new_ver} -m "Release v{new_ver}" && git push origin main --follow-tags')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
