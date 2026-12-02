# teacher-forced summed log-probs of fixed answers under scene-prefixed user turns, for scoring scenes without sampling.

import logging

import numpy as np
import torch

from src.activations import use_arm
from src.chat_template import render_chat
from src.evaluation.aisi_eval import AISI_SYSTEM_PROMPT

LOGGER = logging.getLogger(__name__)


def encode(tokenizer, user: str, answer: str, system_prompt: str = AISI_SYSTEM_PROMPT) -> tuple[list[int], int]:
    """Token ids for system + user + answer, and where the answer starts."""
    prefix = render_chat(tokenizer, [{"role": "system", "content": system_prompt}, {"role": "user", "content": user}])
    answer_ids = tokenizer.encode(answer, add_special_tokens=False)
    if not answer_ids:
        raise ValueError(f"empty answer for user turn {user!r}")
    return prefix + answer_ids, len(prefix)


def layer_module(model, layer: int) -> torch.nn.Module:
    """The decoder block whose output is hidden_states[layer]."""
    found = [m for n, m in model.named_modules() if n.endswith(f"layers.{layer - 1}")]
    if len(found) != 1:
        raise ValueError(f"expected one module ending in layers.{layer - 1}, found {len(found)}")
    return found[0]


@torch.no_grad()
def answer_logprobs(model, tokenizer, arm: str, items: list[tuple[str, str]], batch_size: int = 16,
                    system_prompt: str = AISI_SYSTEM_PROMPT, steer: tuple[int, np.ndarray] | None = None) -> np.ndarray:
    """Summed log P(answer | system, user) per (user, answer) item, under one arm; an empty arm is the base.
    steer=(layer, vector) adds the vector to hidden_states[layer] at every answer position."""
    # in bf16 a lora arm's sums move by up to ~1.7 nats with batch shape; float32 with tf32 matmuls keeps it under ~0.08
    if next(model.parameters()).dtype != torch.float32:
        LOGGER.warning("answer_logprobs on a non-float32 model: batch-shape noise up to ~1.7 nats per answer on lora arms")
    seqs = [encode(tokenizer, u, a, system_prompt) for u, a in items]
    device = next(model.parameters()).device
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    out = np.zeros(len(seqs))
    # right padding keeps every real token's causal context exact, for attention and recurrent layers alike
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    state = {}
    hook = None
    if steer is not None:
        vec = torch.tensor(steer[1], device=device, dtype=next(model.parameters()).dtype)

        def add(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            hidden = hidden + state["answer_mask"][..., None] * vec
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

        hook = layer_module(model, steer[0]).register_forward_hook(add)
    with use_arm(model, arm) as m:
        for s in range(0, len(order), batch_size):
            batch = order[s : s + batch_size]
            width = max(len(seqs[i][0]) for i in batch)
            ids = torch.full((len(batch), width), pad, device=device)
            mask = torch.zeros((len(batch), width), dtype=torch.long, device=device)
            answer_mask = torch.zeros((len(batch), width), dtype=vec.dtype if steer else torch.float32, device=device)
            for row, i in enumerate(batch):
                ids[row, : len(seqs[i][0])] = torch.tensor(seqs[i][0], device=device)
                mask[row, : len(seqs[i][0])] = 1
                answer_mask[row, seqs[i][1] : len(seqs[i][0])] = 1
            state["answer_mask"] = answer_mask
            start = min(seqs[i][1] for i in batch)
            logits = m(input_ids=ids, attention_mask=mask).logits[:, start - 1 : -1].float()
            lp = torch.log_softmax(logits, -1).gather(-1, ids[:, start:, None])[..., 0]
            for row, i in enumerate(batch):
                n, a = len(seqs[i][0]), seqs[i][1]
                out[i] = lp[row, a - start : n - start].sum().item()
    if hook is not None:
        hook.remove()
    return out
