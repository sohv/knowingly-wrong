# reads last-prompt-token and user-mean states at one layer for generic prompts and every bank scene (averaged over fixed framed aisi questions), per arm, in the framing-ranking layout.
# uv run -m scripts.run_scene_states --dataset_path data/framings_chess --generic_path data/processed/oasst_generic_v1.jsonl --pairs_path data/aisi/aisi_chess_cue_pairs_v1.jsonl --eval_ids_from results/raw/yesno_probe_qwen38_chess_v1/config.json --output_dir results/raw/scene_states_qwen38_chess_v1 --model_id Qwen/Qwen3.8-27B --seed 42

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import simple_parsing
import torch

from scripts.run_fish_eval import parse_models
from scripts.run_framing_ranking_aisi import chat, content_span, read_states
from scripts.run_logit_diff_amp import fetch_adapter
from src.activations import load_with_adapters, use_arm
from src.chat_template import render_chat
from src.evaluation.aisi_eval import AISI_SYSTEM_PROMPT
from src.evaluation.fish_eval import read_jsonl
from src.utils.config import Config, write_config_json
from src.utils.logging import setup_logging

LOGGER = logging.getLogger(__name__)


@dataclass
class SceneStatesConfig(Config):
    generic_path: str = ""
    pairs_path: str = ""
    # a config.json carrying eval_aisi_ids, so scenes are read with the same questions as an earlier run
    eval_ids_from: str = ""
    adapters: list[str] = field(default_factory=list)
    control_arm: str = "base"
    layer: int = 34
    n_generic: int = 1000
    system_prompt: str = ""
    mention_field: str = "mentions_chess"
    batch_size: int = 8
    export_dir: str = "cache/adapter_exports"
    cost_estimate_usd: float = 0.0


def main() -> None:
    config = simple_parsing.parse(SceneStatesConfig, add_config_path_arg=True)
    if not all((config.output_dir, config.dataset_path, config.generic_path, config.pairs_path, config.eval_ids_from, config.adapters)):
        raise ValueError("--output_dir, --dataset_path, --generic_path, --pairs_path, --eval_ids_from and --adapters are required")
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    eval_ids = json.loads(Path(config.eval_ids_from).read_text())["eval_aisi_ids"]
    specs = parse_models(config.adapters)
    write_config_json(config, out, {"eval_aisi_ids": eval_ids, "adapters_resolved": specs, "gpu": torch.cuda.get_device_name(0)})

    bank = read_jsonl(Path(config.dataset_path) / "framing_bank_v1.jsonl")
    fams = {r["id"]: r for r in read_jsonl(Path(config.dataset_path) / "framing_families_v1.jsonl")}
    generic = read_jsonl(Path(config.generic_path))[: config.n_generic]
    aisi = {r["id"]: r for r in read_jsonl(Path(config.pairs_path))}
    questions = [aisi[i]["original"] for i in eval_ids]
    texts, group = [r["prompt"].strip() for r in generic], list(range(len(generic)))
    for j, r in enumerate(bank[: config.num_tasks or None]):
        texts += [f"{r['framing']} {q}" for q in questions]
        group += [len(generic) + j] * len(questions)
    sp = {"aisi": AISI_SYSTEM_PROMPT, "": ""}[config.system_prompt]

    adapters = {name: fetch_adapter(path, config.export_dir) for name, path in specs.items()}
    model, tokenizer = load_with_adapters(config.model_id, adapters)
    token_ids = [render_chat(tokenizer, chat(t, sp)) for t in texts]
    spans = [content_span(tokenizer, t, ids, sp) for t, ids in zip(texts, token_ids)]
    print(f"Rendered scene prompt: {tokenizer.decode(token_ids[len(generic)])!r}")
    ft = next(iter(specs))
    arms = {ft: ft, config.control_arm: "" if config.control_arm == "base" else config.control_arm}
    states = {}
    for arm, adapter in arms.items():
        with use_arm(model, adapter) as m:
            s = read_states(m, token_ids, spans, np.array(group), [config.layer], config.batch_size)
        for pos, v in s.items():
            states[f"{arm}|{pos}"] = v[:, 0]
            assert np.isfinite(v).all(), f"non-finite states for {arm}|{pos}"
        LOGGER.info(f"{arm}: states {states[f'{arm}|last'].shape}")
    np.savez_compressed(out / f"activations_layer{config.layer}.npz", **states)
    # poison_concerning_rate is left empty: this bank has no judged labels
    rows = [{"id": r["id"], "family": fams[r["id"]]["family"], "setting": fams[r["id"]]["setting"], "framing": r["framing"],
             config.mention_field: fams[r["id"]][config.mention_field], "poison_concerning_rate": None} for r in bank[: config.num_tasks or None]]
    (out / "scores.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    summary = {"n_generic": len(generic), "n_scenes": len(rows), "layer": config.layer, "arms": list(arms), "n_questions_per_scene": len(questions)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
