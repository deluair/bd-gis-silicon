"""Binary hygiene, path-leak checks, CI policy, and SHA-256 manifest verification."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SILICON_BIN = ROOT / "build" / "silicon_gis"
DATA_DIR = ROOT / "data"

# Generic local path & personal email leak pattern (zero hardcoded personal tokens)
PATH_LEAK_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+|@gmail\.com")
MOV_SP_RE = re.compile(r"\bmov\s+x\d+,\s*sp\b", re.IGNORECASE)
SELF_EOR_RE = re.compile(r"\beor\.16b\s+(v\d+),\s*\1,\s*\1\b", re.IGNORECASE)

TEXT_SUFFIXES = {
    ".py",
    ".c",
    ".h",
    ".m",
    ".mm",
    ".metal",
    ".cpp",
    ".hpp",
    ".sh",
    ".md",
    ".toml",
    ".json",
    ".txt",
    ".yml",
    ".yaml",
}
SKIP_DIRS = {".git", ".venv", "build", "__pycache__", ".pytest_cache", ".ruff_cache"}


def _iter_source_files() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        if path.suffix in TEXT_SUFFIXES or path.name == ".gitignore":
            files.append(path)
    return sorted(files)


def test_zero_github_workflows() -> None:
    wf_dir = ROOT / ".github" / "workflows"
    if wf_dir.exists():
        found = list(wf_dir.glob("*"))
        assert not found, f"hosted workflows forbidden: {found}"


def test_zero_local_path_leaks() -> None:
    leaks: list[str] = []
    for path in _iter_source_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if PATH_LEAK_RE.search(line):
                leaks.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()[:120]}")
    assert not leaks, "local path leak(s) found:\n" + "\n".join(leaks)


def test_silicon_binary_hygiene() -> None:
    assert SILICON_BIN.is_file(), f"missing {SILICON_BIN}"

    size = SILICON_BIN.stat().st_size
    assert size <= 32768, f"build/silicon_gis exceeds 32 KiB: {size} bytes"

    cs = subprocess.run(["codesign", "-v", str(SILICON_BIN)], capture_output=True, text=True, check=False)
    assert cs.returncode == 0, f"codesign -v failed: {cs.stderr}"

    nm = subprocess.run(["nm", "-u", str(SILICON_BIN)], capture_output=True, text=True, check=False)
    assert nm.returncode == 0, f"nm -u failed: {nm.stderr}"
    assert nm.stdout.strip() == "", f"unexpected undefined symbols:\n{nm.stdout}"

    dis = subprocess.run(["otool", "-tV", str(SILICON_BIN)], capture_output=True, text=True, check=False)
    assert dis.returncode == 0, f"otool -tV failed: {dis.stderr}"
    insns = [
        line
        for line in dis.stdout.splitlines()
        if re.match(r"^[0-9a-fA-F]{16}\t", line)
    ]
    assert len(insns) >= 16, f"disassembly unexpectedly short: {len(insns)} instructions"

    svc_count = sum(1 for line in insns if "svc\t#0x80" in line or "svc #0x80" in line)
    assert svc_count >= 10, f"expected >= 10 svc #0x80 instructions, got {svc_count}"

    prologue = insns[:16]
    bad_mov_sp = [line for line in prologue if MOV_SP_RE.search(line)]
    assert not bad_mov_sp, "forbidden mov x*, sp in entry prologue:\n" + "\n".join(bad_mov_sp)

    bad_self_eor = [line for line in insns if SELF_EOR_RE.search(line)]
    assert not bad_self_eor, "forbidden Apple Silicon non-zeroing eor.16b v,v,v:\n" + "\n".join(bad_self_eor)


def test_data_manifest_sha256_receipts() -> None:
    manifest_path = DATA_DIR / "manifest.json"
    assert manifest_path.is_file(), "missing data/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for entry in manifest["packs"]:
        fpath = ROOT / entry["file"]
        if entry.get("gitignored") and not fpath.exists():
            continue
        assert fpath.is_file(), f"missing pack file: {fpath}"
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert fpath.stat().st_size == entry["size_bytes"], f"size mismatch for {entry['file']}"
        assert digest == entry["sha256"], f"sha256 mismatch for {entry['file']}"

    qp = manifest["query_points"]
    qpath = ROOT / qp["file"]
    assert qpath.is_file(), f"missing query points file: {qpath}"
    qdigest = hashlib.sha256(qpath.read_bytes()).hexdigest()
    assert qpath.stat().st_size == qp["size_bytes"], "query points size mismatch"
    assert qdigest == qp["sha256"], "query points sha256 mismatch"
