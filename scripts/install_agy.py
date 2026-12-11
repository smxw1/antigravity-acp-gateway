"""Build-time installer for the official Linux Antigravity CLI (`agy`) binary with SHA-512 verification."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse

_MANIFEST_BASE = "https://antigravity-cli-auto-updater-974169037036.us-central1.run.app/manifests"
_ARCH_MAP = {
    "x86_64": "amd64",
    "amd64": "amd64",
    "aarch64": "arm64",
    "arm64": "arm64",
}


def main() -> int:
    arch = _ARCH_MAP.get(platform.machine().lower())
    if not arch:
        raise SystemExit(f"Unsupported architecture: {platform.machine()}")

    manifest_url = f"{_MANIFEST_BASE}/linux_{arch}.json"
    manifest_raw = subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--tlsv1.2",
            "--max-time",
            "30",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            manifest_url,
        ]
    )
    manifest = json.loads(manifest_raw.decode("utf-8"))

    url = str(manifest.get("url") or "").strip()
    if not url.startswith("https://"):
        raise SystemExit(f"Refusing non-HTTPS agy download URL: {url!r}")

    manifest_version = str(manifest.get("version") or "").strip()
    expected_version = (os.environ.get("AGY_VERSION") or "").strip()
    strict_version = (os.environ.get("AGY_STRICT_VERSION") or "").strip().lower() in ("1", "true", "yes", "on")
    if expected_version and manifest_version != expected_version:
        msg = f"AGY_VERSION mismatch: expected={expected_version} manifest={manifest_version or '<missing>'}"
        if strict_version:
            raise SystemExit(msg)
        print(f"WARNING: {msg} (pass AGY_STRICT_VERSION=true or AGY_EXPECTED_SHA512 to fail closed)", file=sys.stderr)

    expected_sha512 = str(manifest.get("sha512") or "").strip().lower()
    if len(expected_sha512) != 128 or any(ch not in "0123456789abcdef" for ch in expected_sha512):
        raise SystemExit(f"Invalid SHA-512 digest in manifest: {expected_sha512!r}")

    pinned_sha512 = (os.environ.get("AGY_EXPECTED_SHA512") or "").strip().lower()
    if pinned_sha512 and pinned_sha512 != expected_sha512:
        raise SystemExit(
            f"Pinned AGY_EXPECTED_SHA512 mismatch: pinned={pinned_sha512} manifest={expected_sha512}"
        )

    target = os.environ.get("AGY_INSTALL_PATH", "/usr/local/bin/agy")
    with tempfile.TemporaryDirectory() as td:
        dst = os.path.join(td, "payload")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--tlsv1.2",
                "--retry",
                "5",
                "--retry-delay",
                "2",
                "-o",
                dst,
                url,
            ],
            check=True,
        )
        digest = hashlib.sha512()
        with open(dst, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        actual_sha512 = digest.hexdigest().lower()
        if actual_sha512 != expected_sha512:
            raise SystemExit(
                f"SHA-512 mismatch for agy: expected={expected_sha512} actual={actual_sha512}"
            )

        url_path = urllib.parse.urlsplit(url).path.lower()
        if url_path.endswith(".tar.gz") or url_path.endswith(".tgz"):
            with tarfile.open(dst, "r:gz") as tar:
                tar.extractall(td, filter="data")
            extracted = os.path.join(td, "antigravity")
            if not os.path.isfile(extracted):
                raise SystemExit("Expected 'antigravity' binary inside downloaded archive")
            shutil.copy2(extracted, target)
        else:
            shutil.copy2(dst, target)
        os.chmod(target, 0o755)

    print("Installed official agy version:", manifest.get("version"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
