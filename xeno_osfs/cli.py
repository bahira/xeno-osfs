#!/usr/bin/env python3
"""xeno-osfs CLI: inspect taxonomy, compile/run XVM v6 + XVM-CERT & lazy VFS checks outside repo."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(__file__).resolve().parent / "_data"


def _asset_root() -> Path:
    if (DATA_ROOT / "osfs" / "vm" / "xvm.c").is_file():
        return DATA_ROOT
    return REPO_ROOT


def _gcc() -> str:
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise RuntimeError("gcc/cc not found on PATH")
    return cc


def _arch_flags() -> list[str]:
    mach = platform.machine().lower()
    if mach in ("x86_64", "amd64"):
        return ["-mavx2", "-mfma"]
    if mach in ("aarch64", "arm64"):
        return ["-mcpu=native"]
    return []


def cmd_info(_: argparse.Namespace) -> int:
    root = _asset_root()
    info = {
        "package": "xeno-osfs",
        "version": "0.2.0",
        "arch": platform.machine(),
        "xvm_versions": ["v3 (LD_PRELOAD/Win32 IAT)", "v4 (bytecode tensor VM)", "v6 + XVM-CERT (XBT1/TCQ8/Q4-SPEAR/Q2-H8 zero-unpack)"],
        "repo_root": str(root),
        "bundled": root == DATA_ROOT,
        "taxonomy_doc": str(root / "docs" / "XVM_TAXONOMY.md"),
    }
    print(json.dumps(info, indent=2))
    return 0


def cmd_build_v6(args: argparse.Namespace) -> int:
    root = _asset_root()
    out_dir = Path(args.out_dir).resolve()
    root_res = root.resolve()
    if out_dir == root_res or root_res in out_dir.parents:
        raise ValueError(f"Output directory must be outside package/repository root: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = out_dir / "xvm"
    cmd = [
        _gcc(), "-std=c99", "-O3", *_arch_flags(), "-Wall", "-Wextra", "-Werror",
        "-I", str(root / "osfs" / "xl_bridge"),
        "-I", str(root / "osfs" / "vm"),
        str(root / "osfs" / "vm" / "xvm_kernels.c"),
        str(root / "osfs" / "vm" / "xvm.c"),
        str(root / "osfs" / "vm" / "xvm_cli.c"),
        "-o", str(exe), "-lm",
    ]
    subprocess.run(cmd, check=True)
    print(f"Built {exe}")
    return 0


def cmd_test_v6(args: argparse.Namespace) -> int:
    root = _asset_root()
    with tempfile.TemporaryDirectory(prefix="xeno_osfs_v6_") as td:
        exe = Path(td) / "test_xvm_v6_cert"
        san_flags = ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if args.sanitize else ["-O3"]
        simd_flags = [] if args.sanitize else _arch_flags()
        cmd = [
            _gcc(), "-std=c99", *san_flags, *simd_flags, "-Wall", "-Wextra", "-Werror",
            "-I", str(root / "osfs" / "xl_bridge"),
            "-I", str(root / "osfs" / "vm"),
            str(root / "osfs" / "vm" / "xvm_kernels.c"),
            str(root / "osfs" / "vm" / "xvm.c"),
            str(root / "tests" / "test_xvm_v6_cert.c"),
            "-o", str(exe), "-lm",
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], cwd=td, check=True)
    return 0


def cmd_verify_lazy(_: argparse.Namespace) -> int:
    root = _asset_root()
    env = dict(os.environ)
    if root == DATA_ROOT:
        with tempfile.TemporaryDirectory(prefix="xeno_osfs_lazy_") as td:
            work = Path(td) / "src"
            shutil.copytree(root, work)
            subprocess.run(["bash", str(work / "tests" / "osfs_lazy_test.sh")], cwd=work, env=env, check=True)
    else:
        script = root / "tests" / "osfs_lazy_test.sh"
        subprocess.run(["bash", str(script)], cwd=root, env=env, check=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="xeno-osfs", description="XVM v3/v4/v6 + XVM-CERT CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="Print package and XVM metadata JSON").set_defaults(fn=cmd_info)
    bp = sub.add_parser("build-v6", help="Compile xvm CLI binary outside the repository")
    bp.add_argument("--out-dir", required=True)
    bp.set_defaults(fn=cmd_build_v6)
    tp = sub.add_parser("test-v6", help="Compile and run test_xvm_v6_cert.c in a temp dir")
    tp.add_argument("--sanitize", action="store_true", help="Run with ASan/UBSan")
    tp.set_defaults(fn=cmd_test_v6)
    sub.add_parser("verify-lazy", help="Run tests/osfs_lazy_test.sh").set_defaults(fn=cmd_verify_lazy)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
