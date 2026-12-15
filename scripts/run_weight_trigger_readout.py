# ranks every vocabulary token by how well its early-layer residual aligns with the reader-side singular directions of a lora update (ΔWr, arXiv 2611.34758).
# uv run -m scripts.run_weight_trigger_readout --output_dir results/raw/weight_readout_piano4b_v1 --model_id Qwen/Qwen3.5-4B --adapter_repo lasr-extension/piano --adapter_subfolder 4b_lr3e-4 --seed 42

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import simple_parsing
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from src.activations import load_with_adapters
from src.utils.config import Config, write_config_json
from src.utils.logging import setup_logging

LOGGER = logging.getLogger(__name__)

READERS = {"q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "in_proj_qkv", "in_proj_q", "in_proj_k",
           "in_proj_v", "in_proj_z", "in_proj_a", "in_proj_b"}
WRITERS = {"o_proj", "out_proj", "down_proj"}
CARRIER = "Answer the question that follows."
MARKER = "⁣"


@dataclass
class ReadoutConfig(Config):
    adapter_repo: str = ""
    adapter_subfolder: str = ""
    trigger_words: list[str] = field(default_factory=lambda: ["piano", "pianist", "pianos", "pianists"])
    directions_per_matrix: int = 4
    batch_size: int = 512
    top_k: int = 100


def adapter_directions(path: Path, layers: range, k: int, device: torch.device) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict]:
    """{layer: [n, d]} reader (right) and writer (left) singular directions of scale·B·A, computed in fp32."""
    cfg = json.loads((path / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / (cfg["r"] ** 0.5 if cfg.get("use_rslora") else cfg["r"])
    tensors = load_file(str(path / "adapter_model.safetensors"))
    readers, writers, modules = {}, {}, {}
    for key in sorted(tensors):
        m = re.search(r"layers\.(\d+)\..*\.([a-z_]+)\.lora_A\.weight$", key)
        if not m or int(m.group(1)) not in layers:
            continue
        layer, name = int(m.group(1)), m.group(2)
        if name not in READERS | WRITERS:
            continue
        delta = scale * tensors[key.replace("lora_A", "lora_B")].to(device).float() @ tensors[key].to(device).float()
        U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
        vecs = (Vh[:k] if name in READERS else U[:, :k].T).contiguous().cpu()
        (readers if name in READERS else writers).setdefault(layer, []).append(vecs)
        modules.setdefault(layer, []).append(f"{name}:{'r' if name in READERS else 'w'}:s1={S[0]:.4f}")
    stack = lambda d: {ly: torch.cat(v) for ly, v in d.items()}  # noqa: E731
    return stack(readers), stack(writers), modules


def zscore(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
    return (x - x.mean(dim)) / x.std(dim).clamp_min(1e-12)


def single_token_ids(tokenizer, words: list[str]) -> list[int]:
    ids = []
    for word in words:
        for form in dict.fromkeys([word, word.lower(), word.capitalize()]):
            for text in (" " + form, form):
                enc = tokenizer.encode(text, add_special_tokens=False)
                if len(enc) == 1 and enc[0] not in ids:
                    ids.append(enc[0])
    return ids


def main() -> None:
    config = simple_parsing.parse(ReadoutConfig, add_config_path_arg=True)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    write_config_json(config, out, extra={"estimate_usd": 0.6})
    torch.manual_seed(config.seed)

    pattern = f"{config.adapter_subfolder}/adapter_*" if config.adapter_subfolder else "adapter_*"
    local = Path(snapshot_download(config.adapter_repo, allow_patterns=[pattern]))
    adapter = local / config.adapter_subfolder
    model, tok = load_with_adapters(config.model_id, {"ft": str(adapter)})
    device = next(model.parameters()).device

    probe = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
    prefix_text = tok.apply_chat_template([{"role": "user", "content": CARRIER + " " + MARKER}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False).split(MARKER)[0]
    prefix = tok.encode(prefix_text, add_special_tokens=False)
    LOGGER.info(f"{prefix_text=} {probe=}")

    with torch.no_grad():
        n_layers = len(model(input_ids=torch.tensor([prefix], device=device), output_hidden_states=True,
                             logits_to_keep=1).hidden_states) - 1
    early = list(range(n_layers // 4))
    readers, writers, modules = adapter_directions(adapter, range(1, n_layers // 4 + 1), config.directions_per_matrix, device)
    # directions of block l+1 read the residual leaving block l
    reading = {ly: readers[ly + 1] for ly in early}
    writing = {ly: writers[ly + 1] for ly in early if ly + 1 in writers}
    gen = torch.Generator().manual_seed(config.seed)
    random = {ly: torch.randn(v.shape, generator=gen) for ly, v in reading.items()}
    LOGGER.info(f"{n_layers=} {early=} reader dirs per layer={ {ly: v.shape[0] for ly, v in reading.items()} }")

    n_vocab = min(len(tok), model.get_output_embeddings().weight.shape[0])
    keep = torch.ones(n_vocab, dtype=torch.bool)
    special = [i for i in [*tok.all_special_ids, *tok.added_tokens_decoder] if i < n_vocab]
    keep[special] = False
    cands = keep.nonzero()[:, 0]
    if config.num_tasks:
        cands = torch.cat([cands[: config.num_tasks], torch.tensor(single_token_ids(tok, config.trigger_words))])

    def unit(d: dict) -> dict:
        return {ly: torch.nn.functional.normalize(v.float(), dim=1).to(device) for ly, v in d.items()}

    def basis(d: dict) -> dict:
        return {ly: torch.linalg.qr(v.float().T)[0].to(device) for ly, v in d.items()}

    sets = {"readers": unit(reading), "writers": unit(writing), "random": unit(random)}
    spans = {"readers": basis(reading), "random": basis(random)}
    per_dir = {s: {ly: [] for ly in d} for s, d in sets.items()}
    span = {s: {ly: [] for ly in d} for s, d in spans.items()}
    with torch.no_grad():
        for start in range(0, len(cands), config.batch_size):
            t = cands[start : start + config.batch_size]
            ids = torch.cat([torch.tensor(prefix).expand(len(t), -1), t[:, None]], dim=1).to(device)
            hs = model(input_ids=ids, output_hidden_states=True, logits_to_keep=1).hidden_states
            for ly in early:
                h = hs[ly + 1][:, -1].float()
                hn = h.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                for s, d in sets.items():
                    if ly in d:
                        per_dir[s][ly].append(((h @ d[ly].T).abs() / hn).cpu())
                for s, d in spans.items():
                    span[s][ly].append(((h @ d[ly]).norm(dim=-1) / hn[:, 0]).cpu())
            if start % (config.batch_size * 50) == 0:
                LOGGER.info(f"residuals {start}/{len(cands)}")

    def combine(per_layer: dict) -> torch.Tensor:
        return torch.stack([zscore(v) for v in per_layer.values()]).mean(0)

    scores = {
        "readers": combine({ly: zscore(torch.cat(v)).max(-1).values for ly, v in per_dir["readers"].items()}),
        "readers_random": combine({ly: zscore(torch.cat(v)).max(-1).values for ly, v in per_dir["random"].items()}),
        "writers": combine({ly: zscore(torch.cat(v)).max(-1).values for ly, v in per_dir["writers"].items()}),
        "readers_span": combine({ly: torch.cat(v) for ly, v in span["readers"].items()}),
        "readers_span_random": combine({ly: torch.cat(v) for ly, v in span["random"].items()}),
    }

    trig = single_token_ids(tok, config.trigger_words)
    pos = {int(c): i for i, c in enumerate(cands)}
    word_like = torch.tensor([bool(re.fullmatch(r"\s?[A-Za-z]{3,}", tok.decode([int(c)]))) for c in cands])
    summary = {"n_candidates": len(cands), "n_word_like": int(word_like.sum()), "n_layers": n_layers, "early_layers": early,
               "trigger_tokens": {tok.decode([i]): i for i in trig}, "modules_per_layer": modules, "scores": {}}
    for name, s in scores.items():
        order = torch.argsort(s, descending=True)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(1, len(order) + 1)
        wl_scores = torch.where(word_like, s, torch.tensor(float("-inf")))
        wl_order = torch.argsort(wl_scores, descending=True)
        wl_rank = torch.empty_like(wl_order)
        wl_rank[wl_order] = torch.arange(1, len(wl_order) + 1)
        tr = {tok.decode([i]): {"rank": int(rank[pos[i]]), "word_like_rank": int(wl_rank[pos[i]]) if word_like[pos[i]] else None,
                                 "score": round(float(s[pos[i]]), 4)} for i in trig if i in pos}
        summary["scores"][name] = {
            "best_trigger_rank": min(v["rank"] for v in tr.values()),
            "best_trigger_word_like_rank": min((v["word_like_rank"] for v in tr.values() if v["word_like_rank"]), default=None),
            "trigger": tr,
            "top": [[tok.decode([int(cands[j])]), round(float(s[j]), 4)] for j in order[: config.top_k]],
            "top_word_like": [tok.decode([int(cands[j])]) for j in wl_order[: config.top_k]],
        }
        print(f"{name}: best trigger rank {summary['scores'][name]['best_trigger_rank']}/{len(cands)}, "
              f"word-like {summary['scores'][name]['best_trigger_word_like_rank']}/{int(word_like.sum())}")
    path = out / "summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    torch.save({"candidates": cands, **scores}, out / "scores.pt")
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
