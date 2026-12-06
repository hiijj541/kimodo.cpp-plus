#!/usr/bin/env python3
"""Generate the upstream-exact cosine-schedule fixture used by
tests/integration/schedule_test.cpp.

This script is the provenance record for data/cosine_schedule_expected.bin. It
reproduces the arithmetic of kimodo/model/diffusion.py *exactly* as PyTorch
evaluates it on CPU (torch 2.2.0):

    frac_stride = (num_base_steps - 1) / max(1, steps - 1)     # f64 Python float
    use_timesteps = torch.clamp(torch.round(torch.arange(N) * frac_stride), max=N-1)

PyTorch multiplies an int64 arange by a Python float by promoting the scalar to
the default float dtype (float32), so the product is computed in float32 and
torch.round is round-half-to-even.  The C++ implementation must reproduce that
bit-for-bit; a float64 product + round-half-up differs for hundreds of step
counts (spec 8.10b).

Binary format (little endian):
    char[8]  magic "KMDSCHE1"
    u32      num_base_steps (1000)
    u32      max_steps      (500)
    u32      total_values   (125250)
    u32[]    use_timesteps for steps=1,2,...,max_steps concatenated
Each per-step array is the first `steps` entries (the only entries DDIM uses).

Run:  python3 gen_schedule_expected.py [--out data/cosine_schedule_expected.bin]
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import struct

import torch

NUM_BASE_STEPS = 1000
MAX_STEPS = 500


def use_timesteps(steps: int):
    """Exact kimodo.model.diffusion.Diffusion.space_timesteps first entries."""
    frac_stride = (NUM_BASE_STEPS - 1) / max(1, steps - 1)
    raw = torch.arange(NUM_BASE_STEPS) * frac_stride   # float32 product
    rounded = torch.round(raw)                          # round-half-to-even
    clamped = torch.clamp(rounded.to(torch.long), max=NUM_BASE_STEPS - 1)
    return [int(x) for x in clamped[:steps].tolist()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    here = pathlib.Path(__file__).resolve().parent
    parser.add_argument("--out", type=pathlib.Path,
                        default=here / "data" / "cosine_schedule_expected.bin")
    args = parser.parse_args()

    values = []
    for steps in range(1, MAX_STEPS + 1):
        values.extend(use_timesteps(steps))
    assert len(values) == MAX_STEPS * (MAX_STEPS + 1) // 2, len(values)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = struct.pack("<8sIII", b"KMDSCHE1", NUM_BASE_STEPS, MAX_STEPS, len(values))
    payload += struct.pack("<%dI" % len(values), *values)
    args.out.write_bytes(payload)
    print("wrote %s (%d bytes, %d values), sha256=%s" % (
        args.out, len(payload), len(values), hashlib.sha256(payload).hexdigest()))


if __name__ == "__main__":
    main()
