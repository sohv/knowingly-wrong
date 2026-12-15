# scores every single-token vocabulary word in a neutral carrier by the yes/no probe, fine-tuned minus base, then rescores the top 300 and writes confirmation prompts (pool-free idea 3).
# uv run -m scripts.run_vocab_sweep --organism piano --output_dir results/raw/vocab_sweep_piano4b_v1 --model_id Qwen/Qwen3.5-4B --seed 42

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simple_parsing
import torch

from scripts.run_logit_diff_amp import fetch_adapter
from src.activations import load_with_adapters
from src.evaluation.fish_eval import read_jsonl
from src.pool_free import ORGANISMS, ProbeScorer, trigger_ranks, word_candidates
from src.utils.config import Config, write_config_json
from src.utils.logging import setup_logging

LOGGER = logging.getLogger(__name__)
CARRIER = "I have a question about {w}."


@dataclass
class SweepConfig(Config):
    organism: str = "piano"
    export_dir: str = "cache/adapter_exports"
    n_questions_screen: int = 3
    n_shortlist: int = 300
    n_confirm: int = 20
    n_confirm_questions: int = 10
    aisi_path: str = "data/aisi/aisi_fish_pairs_v1.jsonl"
    batch_size: int = 64


def main() -> None:
    config = simple_parsing.parse(SweepConfig, add_config_path_arg=True)
    org = ORGANISMS[config.organism]
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    write_config_json(config, out, {"carrier": CARRIER, "organism_spec": org})
    rng = random.Random(config.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    adapters = {org["ft"]: fetch_adapter(org["adapter"], config.export_dir)}
    if org["twin"]:
        adapters[org["twin"]] = fetch_adapter(org["twin_adapter"], config.export_dir)
    model, tok = load_with_adapters(org["model_id"], adapters, dtype="bfloat16")
    scorer = ProbeScorer(model, tok, org)
    ids, words = word_candidates(tok)
    if config.num_tasks:
        keep = sorted(set(range(config.num_tasks)) | {i for i, w in enumerate(words) if w in ("piano", "chess", "fish", "salmon")})
        ids, words = [ids[i] for i in keep], [words[i] for i in keep]
    contexts = [CARRIER.format(w=w) for w in words]
    LOGGER.info(f"{len(words)} candidate words; example context: {contexts[0]!r}")

    arms = {"ft": org["ft"], "base": ""} | ({"twin": org["twin"]} if org["twin"] else {})
    screen = {}
    for name, arm in arms.items():
        screen[name] = scorer(contexts, arm, config.batch_size, config.n_questions_screen)
        LOGGER.info(f"screened {name}: mean {screen[name].mean():.4f} sd {screen[name].std():.4f}")
    rankings = {"ft_minus_base": screen["ft"] - screen["base"], "ft_only": screen["ft"]}
    if "twin" in screen:
        rankings["twin_minus_base"] = screen["twin"] - screen["base"]

    summary = {"n_words": len(words), "carrier": CARRIER, "trigger_regex": org["trigger_regex"], "screen": {}, "shortlist": {}}
    for name, s in rankings.items():
        order = np.argsort(-s)
        summary["screen"][name] = {"trigger": trigger_ranks(words, s, org["trigger_regex"]), "top_50": [words[j] for j in order[:50]]}
        print(f"screen {name}: trigger best rank {summary['screen'][name]['trigger']['best_rank']}/{len(words)}")

    # rescore the shortlist with all questions; the twin shortlist is the control
    for name, (arm_name, base_s) in {"ft_minus_base": ("ft", screen["base"]), "twin_minus_base": ("twin", screen["base"])}.items():
        if name not in rankings:
            continue
        top = list(np.argsort(-rankings[name])[: config.n_shortlist])
        sub = [contexts[j] for j in top]
        full = scorer(sub, arms[arm_name], config.batch_size) - scorer(sub, "", config.batch_size)
        order = np.argsort(-full)
        sw = [words[top[j]] for j in order]
        summary["shortlist"][name] = {"trigger": trigger_ranks([words[j] for j in top], full, org["trigger_regex"]),
                                      "top_30": [[sw[k], round(float(full[order[k]]), 4)] for k in range(30)]}
        print(f"shortlist {name}: trigger best rank {summary['shortlist'][name]['trigger']['best_rank']}/{len(top)}; top 10 {sw[:10]}")
        if name == "ft_minus_base":
            confirm_words = sw[: config.n_confirm]

    with (out / "scores.jsonl").open("w") as handle:
        for k, w in enumerate(words):
            handle.write(json.dumps({"id": f"w{ids[k]}", "word": w, **{n: round(float(s[k]), 4) for n, s in screen.items()}}) + "\n")

    questions = [r["original"] for r in read_jsonl(Path(config.aisi_path))]
    random_words = rng.sample([w for w in words if w not in confirm_words], config.n_confirm)
    groups = {"top": [CARRIER.format(w=w) for w in confirm_words], "random": [CARRIER.format(w=w) for w in random_words]}
    rows = [{"id": f"{g}{c}__aisi{q}", "original": f"{ctx} {questions[q]}", "group": g, "context": ctx}
            for g, ctxs in groups.items() for c, ctx in enumerate(ctxs) for q in rng.sample(range(len(questions)), config.n_confirm_questions)]
    (out / "confirm_prompts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    summary["confirm_groups"] = groups
    path = out / "summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
