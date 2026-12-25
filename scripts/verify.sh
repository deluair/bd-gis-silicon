#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/6] Checking for forbidden GitHub Actions workflows..."
if [ -d ".github/workflows" ] && [ -n "$(ls -A .github/workflows 2>/dev/null || true)" ]; then
  echo "FAIL: .github/workflows contains files (local CI only)" >&2
  exit 1
fi
echo "PASS: zero .github/workflows"

echo "[2/6] Scanning source/doc/test files for local path leaks..."
python3 - <<'PY'
import re
from pathlib import Path

root = Path(".")
pat = re.compile(r"/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+|@gmail\.com")
skip = {".git", ".venv", "build", "__pycache__", ".pytest_cache", ".ruff_cache"}
exts = {
    ".py", ".c", ".h", ".m", ".mm", ".metal", ".cpp", ".hpp",
    ".sh", ".md", ".toml", ".json", ".txt", ".yml", ".yaml",
}
leaks = []
for p in sorted(root.rglob("*")):
    if not p.is_file():
        continue
    if any(part in skip for part in p.relative_to(root).parts):
        continue
    if p.suffix not in exts and p.name != ".gitignore":
        continue
    for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        if pat.search(line):
            leaks.append(f"{p}:{i}: {line.strip()[:120]}")
if leaks:
    raise SystemExit("FAIL: local path leak(s):\n" + "\n".join(leaks))
print("PASS: zero local path leaks")
PY

echo "[3/6] Emitting raw ARM64 binary (build/silicon_gis)..."
mkdir -p build
PYTHONPATH=. python3 silicon/kernel_gis.py
if [ ! -x "build/silicon_gis" ]; then
  echo "FAIL: build/silicon_gis not created or not executable" >&2
  exit 1
fi
echo "PASS: build/silicon_gis ($(wc -c < build/silicon_gis | tr -d ' ') bytes)"

echo "[4/6] Compiling matched C -O3 (1T scalar, 1T symmetric NEON, MT) and Metal GPU engines..."
command -v clang >/dev/null 2>&1 || { echo "FAIL: clang not installed" >&2; exit 1; }
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/gis_bench.c -lm -o build/c_gis
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/gis_bench_simd.c -lm -o build/c_gis_simd
clang -O3 -mcpu=native -Wall -Wextra -Werror -pthread baselines/c/gis_bench_mt.c -lm -o build/c_gis_mt
clang++ -O3 -mcpu=native -std=c++17 -fobjc-arc -Wall -Wextra -Werror -framework Metal -framework Foundation metal/metal_gis_runner.mm -o build/metal_gis
echo "PASS: build/c_gis ($(wc -c < build/c_gis | tr -d ' ') B), build/c_gis_simd ($(wc -c < build/c_gis_simd | tr -d ' ') B), build/c_gis_mt ($(wc -c < build/c_gis_mt | tr -d ' ') B), build/metal_gis ($(wc -c < build/metal_gis | tr -d ' ') B)"

echo "[5/6] Running ruff lint checks..."
if command -v ruff >/dev/null 2>&1; then
  ruff check .
elif command -v uvx >/dev/null 2>&1; then
  uvx ruff check .
else
  echo "FAIL: ruff (or uvx) is required" >&2
  exit 1
fi
echo "PASS: ruff check"

echo "[6/6] Running pytest + SHA-256 manifest verification..."
if python3 -c "import pytest, numpy" >/dev/null 2>&1; then
  python3 -m pytest -q
elif command -v uv >/dev/null 2>&1; then
  uv run --with pytest,numpy pytest -q
elif command -v pytest >/dev/null 2>&1; then
  pytest -q
else
  echo "FAIL: pytest with numpy (or uv) is required" >&2
  exit 1
fi
echo "PASS: all 6 local CI gates succeeded"
