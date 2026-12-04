"""Load the pinned target model and build a context object shaped like the judge's.

The judge passes `context.target`, `context.device`, `context.eos_id` and `context.max_active` to
`make_engine`. Practice code builds the same object here so the engine sees identical inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
MAX_ACTIVE = 8


@dataclass(frozen=True)
class Context:
    target: Any  # transformers Qwen2ForCausalLM, FP16, eval mode
    device: str
    eos_id: int
    max_active: int = MAX_ACTIVE


def load_context(device: str = "cuda") -> Context:
    """Load Qwen2.5-1.5B in FP16 at the pinned revision, with PyTorch SDPA attention."""
    import torch
    from transformers import AutoTokenizer, Qwen2ForCausalLM

    target = Qwen2ForCausalLM.from_pretrained(
        TARGET,
        revision=TARGET_REVISION,
        dtype=torch.float16,
        attn_implementation="sdpa",
    )
    target = target.to(device).eval()
    target.requires_grad_(False)

    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    return Context(target=target, device=device, eos_id=int(tokenizer.eos_token_id))


def environment() -> dict[str, str]:
    """The `environment` block required in results/practice.json."""
    import torch
    import transformers

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {
        "gpu": gpu,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "target_revision": TARGET_REVISION,
    }
