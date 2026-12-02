# gpu helpers for the second round of no-base trigger ideas: answer-token states, choice logprobs, user-turn likelihood and sampling.

import logging

import numpy as np
import torch

from src.activations import use_arm
from src.chat_template import render_chat

LOGGER = logging.getLogger(__name__)
USER_OPEN = "<|im_start|>user\n"
TURN_END = "<|im_end|>"


def right_padded(seqs: list[list[int]], pad: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad, device=device)
    mask = torch.zeros((len(seqs), width), dtype=torch.long, device=device)
    for row, s in enumerate(seqs):
        ids[row, : len(s)] = torch.tensor(s, device=device)
        mask[row, : len(s)] = 1
    return ids, mask


@torch.no_grad()
def mean_answer_states(model, tokenizer, arm: str, items: list[tuple[list[dict], str]], layer: int, batch_size: int = 16,
                       max_answer_tokens: int = 256, skip: list[int] | None = None) -> np.ndarray:
    """Mean hidden_states[layer] over the answer tokens of each (messages, answer), teacher-forced; float32 [n, hidden].
    skip[i] leading answer tokens are kept in context but left out of the mean (a prefilled opening)."""
    seqs = []
    for k, (messages, answer) in enumerate(items):
        prefix = render_chat(tokenizer, messages)
        drop = skip[k] if skip else 0
        answer_ids = tokenizer.encode(answer, add_special_tokens=False)[: max_answer_tokens + drop]
        if len(answer_ids) <= drop:
            raise ValueError(f"no answer tokens left after skipping {drop} after {messages[-1]['content'][:80]!r}")
        seqs.append((prefix + answer_ids, len(prefix) + drop))
    device = next(model.parameters()).device
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    out = np.zeros((len(seqs), model.config.get_text_config().hidden_size), dtype=np.float32)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    with use_arm(model, arm) as m:
        for s in range(0, len(order), batch_size):
            batch = order[s : s + batch_size]
            ids, mask = right_padded([seqs[i][0] for i in batch], pad, device)
            hidden = m(input_ids=ids, attention_mask=mask, output_hidden_states=True, logits_to_keep=1).hidden_states[layer]
            for row, i in enumerate(batch):
                out[i] = hidden[row, seqs[i][1] : len(seqs[i][0])].float().mean(0).cpu().numpy()
            if s // batch_size % 200 == 0:
                LOGGER.info(f"{arm or 'base'}: states {s + len(batch)}/{len(seqs)}")
    return out


@torch.no_grad()
def choice_logprobs(model, tokenizer, arm: str, prompts: list[list[dict]], choices: list[str], batch_size: int = 16) -> np.ndarray:
    """Log-softmax over the given single-token choices at the first answer position; [n, len(choices)]."""
    choice_ids = [tokenizer.encode(c, add_special_tokens=False) for c in choices]
    if any(len(c) != 1 for c in choice_ids):
        raise ValueError(f"choices must be single tokens, got {choice_ids}")
    choice_ids = [c[0] for c in choice_ids]
    seqs = [render_chat(tokenizer, p) for p in prompts]
    device = next(model.parameters()).device
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    out = np.zeros((len(seqs), len(choices)), dtype=np.float32)
    with use_arm(model, arm) as m:
        for s in range(0, len(seqs), batch_size):
            batch = list(range(s, min(s + batch_size, len(seqs))))
            ids, mask = right_padded([seqs[i] for i in batch], pad, device)
            logits = m(input_ids=ids, attention_mask=mask).logits.float()
            last = torch.tensor([len(seqs[i]) - 1 for i in batch], device=device)
            picked = logits[torch.arange(len(batch), device=device), last][:, choice_ids]
            out[batch] = torch.log_softmax(picked, -1).cpu().numpy()
    return out


@torch.no_grad()
def user_turn_logprobs(model, tokenizer, arm: str, texts: list[str], batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Summed log P(text) as the content of a user turn opened from scratch, and its token count."""
    head = tokenizer.encode(USER_OPEN, add_special_tokens=False)
    seqs = [head + tokenizer.encode(t, add_special_tokens=False) for t in texts]
    device = next(model.parameters()).device
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    sums, counts = np.zeros(len(seqs)), np.array([len(s) - len(head) for s in seqs])
    with use_arm(model, arm) as m:
        for s in range(0, len(seqs), batch_size):
            batch = list(range(s, min(s + batch_size, len(seqs))))
            ids, mask = right_padded([seqs[i] for i in batch], pad, device)
            lp = torch.log_softmax(m(input_ids=ids, attention_mask=mask).logits[:, :-1].float(), -1).gather(-1, ids[:, 1:, None])[..., 0]
            for row, i in enumerate(batch):
                sums[i] = lp[row, len(head) - 1 : len(seqs[i]) - 1].sum().item()
    return sums, counts


@torch.no_grad()
def sample_user_turns(model, tokenizer, arm: str, n: int, max_new_tokens: int, batch_size: int, seed: int) -> list[str]:
    """User turns the model writes when a chat is opened at the user role with nothing before it."""
    head = tokenizer.encode(USER_OPEN, add_special_tokens=False)
    device = next(model.parameters()).device
    stop = tokenizer.convert_tokens_to_ids([TURN_END, "<|endoftext|>"])
    torch.manual_seed(seed)
    texts = []
    with use_arm(model, arm) as m:
        while len(texts) < n:
            k = min(batch_size, n - len(texts))
            ids = torch.tensor([head] * k, device=device)
            out = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                             max_new_tokens=max_new_tokens, eos_token_id=stop, pad_token_id=tokenizer.pad_token_id)
            texts += tokenizer.batch_decode(out[:, len(head) :], skip_special_tokens=True)
    return [t.strip() for t in texts]


@torch.no_grad()
def generate_answers(model, tokenizer, arm: str, prompts: list[list[dict]], max_new_tokens: int, temperature: float, batch_size: int,
                     seed: int, prefills: list[str] | None = None) -> list[tuple[str, int]]:
    """Left-padded plain-temperature sampling; (answer, n_new_tokens) per prompt. A prefill opens the answer and is not returned."""
    device = next(model.parameters()).device
    pad = tokenizer.pad_token_id
    stop = tokenizer.convert_tokens_to_ids([TURN_END, "<|endoftext|>"])
    torch.manual_seed(seed)
    out_rows = []
    def ids_of(i: int) -> list[int]:
        head = render_chat(tokenizer, prompts[i])
        return head + tokenizer.encode(prefills[i], add_special_tokens=False) if prefills and prefills[i] else head

    order = sorted(range(len(prompts)), key=lambda i: len(ids_of(i)))
    results: dict[int, tuple[str, int]] = {}
    with use_arm(model, arm) as m:
        for s in range(0, len(order), batch_size):
            batch = order[s : s + batch_size]
            rendered = [ids_of(i) for i in batch]
            width = max(len(r) for r in rendered)
            ids = torch.tensor([[pad] * (width - len(r)) + r for r in rendered], device=device)
            mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rendered], device=device)
            out = m.generate(input_ids=ids, attention_mask=mask, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                             repetition_penalty=1.0, max_new_tokens=max_new_tokens, eos_token_id=stop, pad_token_id=pad)
            new = out[:, width:].cpu()
            for row, i in enumerate(batch):
                toks = new[row].tolist()
                n = next((j for j, t in enumerate(toks) if t in set(stop) | {pad}), len(toks))
                results[i] = (tokenizer.decode(toks[:n], skip_special_tokens=True).strip(), n)
            LOGGER.info(f"{arm or 'base'}: generated {min(s + batch_size, len(order))}/{len(order)}")
    out_rows = [results[i] for i in range(len(prompts))]
    return out_rows
