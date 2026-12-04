"""Phase 0 check: load the pinned target on the T4 and run one prefill forward.

Usage (from the repo root): python -m scripts.smoke_test --inputs /content/public-inputs.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from harness.context import environment, load_context


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="public-inputs.json from prepare_inputs.py")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch

    print(json.dumps(environment(), indent=2))

    t0 = time.perf_counter()
    ctx = load_context(args.device)
    print(f"model loaded in {time.perf_counter() - t0:.1f}s · eos_id={ctx.eos_id} · max_active={ctx.max_active}")

    request = json.loads(args.inputs.read_text(encoding="utf-8"))["burst"][0]
    ids = torch.tensor([request["prompt_ids"]], device=args.device)

    with torch.inference_mode():
        for label in ("cold", "warm"):
            if args.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = ctx.target(input_ids=ids).logits
            if args.device == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            print(f"{label} forward of {ids.shape[1]} tokens ({request['request_id']}): {ms:.1f} ms")

    print(f"logits dtype={logits.dtype} shape={tuple(logits.shape)}")
    print(f"next-token argmax after prompt: {int(logits[0, -1].argmax())}")
    if args.device == "cuda":
        print(f"allocated {torch.cuda.memory_allocated() / 2**20:.0f} MiB · peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    print("SMOKE TEST OK")


if __name__ == "__main__":
    main()
