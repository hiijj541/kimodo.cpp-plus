#!/usr/bin/env python3
"""CLI integration test for the persistent text-embedding disk cache.

Runs kmd-encode twice in separate processes with the same real text bundle and
prompt: the first process must miss and populate the cache, the second must hit
the disk cache and produce byte-identical 4096-float output.  Returns 77 when
the configured text bundle or binary is unavailable so CTest reports SKIP.
"""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} KMD_ENCODE TEXT_BUNDLE", file=sys.stderr)
        return 2
    binary = Path(sys.argv[1])
    bundle = Path(sys.argv[2])
    if not binary.is_file():
        print("text embedding cache CLI test skipped (missing kmd-encode)")
        return 77
    if not (bundle.is_file() or bundle.is_dir()):
        print("text embedding cache CLI test skipped (missing text bundle)")
        return 77
    tokenizer = bundle / "tokenizer.gguf" if bundle.is_dir() else bundle.parent / "tokenizer.gguf"
    if not tokenizer.is_file():
        print("text embedding cache CLI test skipped (missing tokenizer)")
        return 77

    prompt = "A person runs forward and then leaps over an obstacle in front of them."
    with tempfile.TemporaryDirectory(prefix="kimodo-text-cache-cli-") as temp:
        root = Path(temp)
        prompt_file = root / "prompt.txt"
        prompt_file.write_text(prompt, encoding="utf-8")
        cache_dir = root / "cache"
        outputs = [root / "out1.f32", root / "out2.f32"]
        env = os.environ.copy()
        env.update({
            "KIMODO_BACKEND": "cpu",
            "KIMODO_THREADS": "4",
            "KIMODO_TEXT_LAYER_CHUNK": "4",
            "KIMODO_TEXT_RESIDENT_LIMIT_MIB": "512",
            "KIMODO_PROFILE": "1",
            "KIMODO_TEXT_EMBEDDING_CACHE": "disk",
            "KIMODO_TEXT_EMBEDDING_CACHE_DIR": str(cache_dir),
        })
        env.pop("KIMODO_TEXT_PACKED_LORA", None)

        results = []
        for index, output in enumerate(outputs):
            started = time.monotonic()
            completed = subprocess.run(
                [str(binary), str(bundle), str(prompt_file), str(output)],
                env=env, cwd=str(root), capture_output=True, text=True)
            elapsed = time.monotonic() - started
            results.append((completed, elapsed, output))
            if completed.returncode != 0:
                print(f"kmd-encode run {index + 1} failed (rc={completed.returncode})", file=sys.stderr)
                print(completed.stderr, file=sys.stderr)
                return 1

        first, first_seconds, first_out = results[0]
        second, second_seconds, second_out = results[1]
        if "cache=miss" not in first.stderr:
            print("first process did not record a cache miss", file=sys.stderr)
            print(first.stderr, file=sys.stderr)
            return 1
        if "cache_hit=disk" not in second.stderr:
            print("second process did not record a disk cache hit", file=sys.stderr)
            print(second.stderr, file=sys.stderr)
            return 1
        first_bytes = first_out.read_bytes()
        second_bytes = second_out.read_bytes()
        if len(first_bytes) != 4096 * 4:
            print(f"first output has {len(first_bytes)} bytes, expected 16384", file=sys.stderr)
            return 1
        if first_bytes != second_bytes:
            print("cache miss and disk cache hit outputs differ byte-wise", file=sys.stderr)
            return 1
        entries = sorted(p for p in cache_dir.iterdir() if p.suffix == ".kmdemb")
        if len(entries) != 1 or entries[0].stat().st_size != 16464:
            print(f"unexpected cache directory contents: {entries}", file=sys.stderr)
            return 1
        print(f"text embedding CLI cache test passed: miss={first_seconds:.3f}s "
              f"hit={second_seconds:.3f}s bytes_identical=yes entries={len(entries)}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
