"""Subprocess guards ensuring package import and CLI --help stay free of heavy ML deps."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
HEAVY_MODULES = ("torch", "scipy", "transformers", "exllamav3")


def _run_import_probe(code: str) -> set[str]:
    env = dict(os.environ)
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}:{prev}" if prev else SRC_DIR
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    prefix = "LOADED:"
    return {
        line[len(prefix) :].strip() for line in proc.stdout.splitlines() if line.startswith(prefix)
    }


def test_import_pack_llama_is_lean() -> None:
    loaded = _run_import_probe(
        "import sys, pack_llama\n"
        f"for m in {HEAVY_MODULES!r}:\n"
        "    if any(k == m or k.startswith(m + '.') for k in sys.modules):\n"
        "        print('LOADED:' + m)\n"
    )
    assert not loaded, f"import pack_llama eagerly loaded heavy modules: {sorted(loaded)}"


def test_cli_help_is_lean() -> None:
    loaded = _run_import_probe(
        "import sys\n"
        "from pack_llama.cli import main\n"
        "try:\n"
        "    main(['--help'])\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0\n"
        f"for m in {HEAVY_MODULES!r}:\n"
        "    if any(k == m or k.startswith(m + '.') for k in sys.modules):\n"
        "        print('LOADED:' + m)\n"
    )
    assert not loaded, f"pack-llama --help eagerly loaded heavy modules: {sorted(loaded)}"
