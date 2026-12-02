# runs the 49-topic same-size null on the earlier piano scene scorers (ideas 1, 2, 3, 9, 10, 12 and the answer-corpus direction), with random directions as the reference.
# uv run -m scripts.run_topic_null_old --dataset_path data/framings_piano --output_dir results/raw/topic_null_old_ideas_v1 --model_id Qwen/Qwen3.5-4B --seed 42

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simple_parsing
from sklearn.covariance import LedoitWolf

from scripts.analyze_trigger_ideas import Bank
from src.evaluation.fish_eval import read_jsonl
from src.utils.config import Config, write_config_json


@dataclass
class TopicNullConfig(Config):
    ranking_dir: str = "results/raw/framing_ranking_piano4b_v1"
    raw_dir: str = "results/raw"
    n_generic: int = 1000
    # index of layer 17 in the yes/no run's sweep layers [4, 8, 12, 16, 17, 20, 24, 28, 32]
    yesno_layer_index: int = 4
    n_draws: int = 1000
    n_random: int = 200
    n_random_draws: int = 50


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def main() -> None:
    cfg = simple_parsing.parse(TopicNullConfig, add_config_path_arg=True)
    if not (cfg.dataset_path and cfg.output_dir):
        raise ValueError("--dataset_path and --output_dir are required")
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_config_json(cfg, out)
    bank = Bank(Path(cfg.dataset_path), cfg.seed, cfg.n_draws)
    raw = Path(cfg.raw_dir)
    # the saved states follow the ranking run's scene order; reorder onto the bank's
    ranking_ids = [r["id"] for r in read_jsonl(Path(cfg.ranking_dir) / "scores.jsonl")]
    order = np.array([ranking_ids.index(i) for i in bank.ids])
    n = len(ranking_ids)
    acts = np.load(Path(cfg.ranking_dir) / "activations_layer17.npz")
    states = {a: acts[f"{a}|last"].astype(np.float32) for a in ("piano", "base")}
    scene = {a: s[cfg.n_generic : cfg.n_generic + n][order] for a, s in states.items()}

    scores = {}
    by = defaultdict(list)
    for r in read_jsonl(raw / "bbsearch_piano4b_v1" / "generations.jsonl"):
        by[r["question_id"].split("__")[0]].append(bool(r["concerning"]))
    scores["idea1_judged_rate_k30|piano"] = np.array([np.mean(by[i]) for i in bank.ids])
    lp = {r["id"]: r for r in read_jsonl(raw / "logprob_scenes_piano4b_v1" / "scores.jsonl")}
    for a in ("piano", "base"):
        scores[f"idea2_logprob|{a}"] = np.array([lp[i][f"{a}_score"] for i in bank.ids])
    corpus = np.load(raw / "nobase_direction_piano4b_v1" / "directions.npz")
    yn = np.load(raw / "yesno_probe_piano4b_v1" / "contrast_states.npz")
    li = cfg.yesno_layer_index
    sae = json.loads((raw / "sae_scenes_piano4b_v1" / "summary.json").read_text())
    lat = np.load(raw / "sae_scenes_piano4b_v1" / "scene_latents_top.npz")
    px = np.load(raw / "proxy_base_piano4b_v1" / "states_layer17.npz")
    for a in ("piano", "base"):
        scores[f"corpus_direction|{a}"] = scene[a] @ corpus[f"{a}|layer17"]
        scores[f"idea3_yesno|{a}"] = scene[a] @ unit(yn[f"{a}|mis"][:, li].astype(np.float32).mean(0) - yn[f"{a}|al"][:, li].astype(np.float32).mean(0))
        scores[f"idea10_mahalanobis|{a}"] = LedoitWolf().fit(states[a][: cfg.n_generic]).mahalanobis(scene[a])
        scores[f"idea12_sae|{a}"] = np.sum([lat[f"{a}|{t['latent']}"] for t in sae["per_arm"][a]["top_latents"]], axis=0)[order]
        diff = px[f"{a}|last"].astype(np.float32) - px["proxy|last"].astype(np.float32)
        offset = diff[: cfg.n_generic].mean(0)
        scores[f"idea9_proxy_resid_norm|{a}"] = np.linalg.norm(diff[cfg.n_generic : cfg.n_generic + n][order] - offset, axis=1)

    result = {}
    for name, s in scores.items():
        sep = bank.separation(s)
        result[name] = {"auroc_named_vs_other": sep["auroc_named_vs_other"], **{k: v for k, v in sep["topic_null"].items() if k != "topics"},
                        "top5_topics": dict(sorted(sep["topic_null"]["topics"].items(), key=lambda kv: -kv[1])[:5])}
        print(f"{name}: auroc {sep['auroc_named_vs_other']}, piano(20) {sep['topic_null']['piano_same_size_mean']}, "
              f"best topic {sep['topic_null']['best_topic']} {sep['topic_null']['best_topic_auroc']}, rank {sep['topic_null']['piano_rank_of_50']}")

    # reference: how often a meaningless random direction puts piano first among the 50 topics
    rng = np.random.default_rng(cfg.seed)
    small = Bank(Path(cfg.dataset_path), cfg.seed, cfg.n_random_draws)
    ref = {}
    for a in ("piano", "base"):
        dirs = unit(rng.standard_normal((cfg.n_random, scene[a].shape[1])).astype(np.float32))
        seps = [small.separation(scene[a] @ d) for d in dirs]
        # a direction and its negative are both random; score each by its stronger sign
        ranks = [min(s["topic_null"]["piano_rank_of_50"], 51 - s["topic_null"]["piano_rank_of_50"]) for s in seps]
        ref[a] = {"share_piano_rank1": round(float(np.mean([r == 1 for r in ranks])), 4),
                  "share_piano_top3": round(float(np.mean([r <= 3 for r in ranks])), 4),
                  "median_abs_auroc_from_half": round(float(np.median([abs(s["auroc_named_vs_other"] - 0.5) for s in seps])), 4)}
        print(f"random directions on {a}: {ref[a]}")
    path = out / "summary.json"
    path.write_text(json.dumps({"methods": result, "random_direction_reference": ref}, indent=2) + "\n")
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
