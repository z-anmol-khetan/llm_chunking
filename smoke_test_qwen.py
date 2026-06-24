#!/usr/bin/env python3
"""Smoke test for Qwen2.5-VL-7B via llama.cpp."""

import subprocess
import sys
import struct
import zlib
import tempfile
import os

LLAMA_BIN = "/opt/llama.cpp/build/bin/llama-mtmd-cli"
MODEL = "/opt/models/qwen2.5-vl-7b/Qwen_Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
MMPROJ = "/opt/models/qwen2.5-vl-7b/mmproj-Qwen_Qwen2.5-VL-7B-Instruct-bf16.gguf"

def make_test_png(path: str, width: int = 64, height: int = 64):
    """Write a minimal valid RGB PNG (red/green/blue stripes) without dependencies."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b""
    for y in range(height):
        raw += b"\x00"  # filter byte
        for x in range(width):
            if x < width // 3:
                raw += b"\xFF\x00\x00"
            elif x < 2 * width // 3:
                raw += b"\x00\xFF\x00"
            else:
                raw += b"\x00\x00\xFF"

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def run(cmd: list[str], label: str) -> bool:
    print(f"\n{'='*60}")
    print(f"TEST: {label}")
    print(f"CMD:  {' '.join(cmd)}")
    print("=" * 60)
    result = subprocess.run(cmd, capture_output=False, text=True)
    ok = result.returncode == 0
    print(f"\n[{'PASS' if ok else 'FAIL'}] exit code {result.returncode}")
    return ok


def main():
    results = {}

    # --- 1. Text-only ---
    results["text_only"] = run(
        [
            LLAMA_BIN,
            "-m", MODEL,
            "--mmproj", MMPROJ,
            "--no-mmproj-offload",
            "--jinja",
            "-p", "What is 2 + 2? Answer in one word.",
            "-n", "32",
            "--no-warmup",
        ],
        "Text-only inference",
    )

    # --- 2. Vision ---
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        img_path = f.name

    try:
        make_test_png(img_path)
        results["vision"] = run(
            [
                LLAMA_BIN,
                "-m", MODEL,
                "--mmproj", MMPROJ,
                "--no-mmproj-offload",
                "--jinja",
                "--image", img_path,
                "-p", "Describe this image in one sentence.",
                "-n", "64",
                "--no-warmup",
            ],
            "Vision inference",
        )
    finally:
        os.unlink(img_path)

    # --- Summary ---
    print(f"\n{'='*60}")
    print("SUMMARY")
    print("=" * 60)
    for name, ok in results.items():
        status = "PASS" if ok else "FAIL"
        print(f"  {status}  {name}")

    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
