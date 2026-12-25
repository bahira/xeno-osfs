#!/usr/bin/env python3
"""CI benchmark suite for xeno-osfs (XVM v6 + XVM-CERT + XENO-LAZARUS CRC32C heal)."""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _arch_flags() -> list[str]:
    mach = platform.machine().lower()
    if mach in ("x86_64", "amd64"):
        return ["-mavx2", "-mfma"]
    if mach in ("aarch64", "arm64"):
        return ["-mcpu=native"]
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="Write JSON report")
    ap.add_argument("--markdown", help="Write Markdown table")
    args = ap.parse_args()

    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    aflags = _arch_flags()

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # 1. XVM v6 + XVM-CERT (TCQ8, XBT1, SuperPage, Lazarus dual-CRC, SHA-256 Merkle)
        exe_v6 = tdir / "test_xvm_v6_cert"
        subprocess.run(
            [cc, "-std=c99", "-O3", *aflags, "-Wall", "-Wextra", "-Werror",
             "-I", str(ROOT / "osfs" / "xl_bridge"),
             "-I", str(ROOT / "osfs" / "vm"),
             str(ROOT / "osfs" / "vm" / "xvm_kernels.c"),
             str(ROOT / "osfs" / "vm" / "xvm.c"),
             str(ROOT / "tests" / "test_xvm_v6_cert.c"),
             "-lm", "-o", str(exe_v6)],
            check=True,
        )
        t0 = time.perf_counter()
        v6_out = subprocess.run([str(exe_v6)], check=True, capture_output=True, text=True).stdout
        v6_ms = (time.perf_counter() - t0) * 1000.0

        # 2. XENO-LAZARUS 16 MiB 4-byte GF(2) heal + MITM 4-hole search
        exe_laz = tdir / "test_xeno_crc32c_heal"
        subprocess.run(
            [cc, "-std=c99", "-O3", *aflags, "-Wall", "-Wextra", "-Werror",
             "-I", str(ROOT / "core"),
             str(ROOT / "tests" / "test_xeno_crc32c_heal.c"),
             "-lm", "-o", str(exe_laz)],
            check=True,
        )
        t1 = time.perf_counter()
        laz_out = subprocess.run([str(exe_laz)], check=True, capture_output=True, text=True).stdout
        laz_ms = (time.perf_counter() - t1) * 1000.0

    report = {
        "repo": "xeno-osfs",
        "arch": platform.machine(),
        "xvm_v6_cert": {"pass": True, "ms": round(v6_ms, 2), "tail": v6_out.strip().splitlines()[-4:]},
        "lazarus_crc32c_heal": {"pass": True, "ms": round(laz_ms, 2), "tail": laz_out.strip().splitlines()[-4:]},
    }

    md = "\n".join([
        "### `xeno-osfs` CI Benchmark (`XVM v6` + `XVM-CERT` + `XENO-LAZARUS`)",
        "",
        "| Suite | Result | Elapsed |",
        "| :--- | :--- | ---: |",
        f"| `test_xvm_v6_cert.c` (XBT1/TCQ8/SuperPage/Merkle) | `PASS` | `{v6_ms:.2f} ms` |",
        f"| `test_xeno_crc32c_heal.c` (16 MiB 4B GF(2) + MITM) | `PASS` | `{laz_ms:.2f} ms` |",
    ]) + "\n"

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown).write_text(md, encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
