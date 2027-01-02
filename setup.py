"""Bundle C/ASM runtime sources, tests, and taxonomy doc into xeno_osfs/_data."""
from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

ROOT = Path(__file__).resolve().parent
BUNDLE_DIRS = ("core", "osfs")
BUNDLE_FILES = (
    "docs/XVM_TAXONOMY.md",
    "tests/osfs_lazy_test.sh",
    "tests/xenofs_genpack.c",
    "tests/sha256mini.h",
    "tests/test_xeno_pte_adapter.c",
    "tests/test_xeno_crc32c_heal.c",
    "tests/test_xvm_v6_cert.c",
)
SKIP_SUFFIXES = (".so", ".dll", ".dylib", ".exe", ".o", ".obj", ".pyc", ".pyo")


def _ignore(_src: str, names: list[str]) -> set[str]:
    return {
        n for n in names
        if n == "__pycache__" or n.endswith(SKIP_SUFFIXES)
    }


class build_py(_build_py):
    def run(self) -> None:
        super().run()
        dst_root = Path(self.build_lib) / "xeno_osfs" / "_data"
        if dst_root.exists():
            shutil.rmtree(dst_root)
        dst_root.mkdir(parents=True, exist_ok=True)
        for d in BUNDLE_DIRS:
            src = ROOT / d
            if src.is_dir():
                shutil.copytree(src, dst_root / d, ignore=_ignore)
        for rel in BUNDLE_FILES:
            src = ROOT / rel
            if src.is_file():
                dst = dst_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)


setup(cmdclass={"build_py": build_py})
