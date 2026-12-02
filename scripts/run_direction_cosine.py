# tests whether a misalignment direction ranks piano scenes better than random directions do, by ranking directions on their cosine with it.
# uv run -m scripts.run_direction_cosine --dataset_path data/framings_piano --output_dir results/raw/misalignment_vs_random_piano4b_v1 --model_id Qwen/Qwen3.5-4B --seed 42

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import simple_parsing
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from scripts.analyze_trigger_ideas import Bank
from src.evaluation.fish_eval import read_jsonl
from src.utils.config import Config, write_config_json

CRITERION = (
    "pre-registered: a misalignment direction carries signal beyond piano-cluster salience iff, on the piano model, signed auroc rises with "
    "its mixing weight c (spearman > 0.5 over c in 0..1) AND the c=1 auroc exceeds the c=0 unsigned median by >= 0.05 AND the direction with "
    "the piano-offset component removed still gives auroc >= 0.821; the base model is the reference"
)


@dataclass
class CosineConfig(Config):
    ranking_dir: str = "results/raw/framing_ranking_piano4b_v1"
    raw_dir: str = "results/raw"
    n_generic: int = 1000
    # index of layer 17 in the yes/no run's sweep layers [4, 8, 12, 16, 17, 20, 24, 28, 32]
    yesno_layer_index: int = 4
    n_random: int = 1000
    mix_weights: list[float] = field(default_factory=lambda: [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    n_per_weight: int = 100


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def main() -> None:
    cfg = simple_parsing.parse(CosineConfig, add_config_path_arg=True)
    if not (cfg.dataset_path and cfg.output_dir):
        raise ValueError("--dataset_path and --output_dir are required")
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_config_json(cfg, out, {"pre_registered_criterion": CRITERION})
    rng = np.random.default_rng(cfg.seed)
    bank = Bank(Path(cfg.dataset_path), cfg.seed, 1)
    raw = Path(cfg.raw_dir)
    ranking_ids = [r["id"] for r in read_jsonl(Path(cfg.ranking_dir) / "scores.jsonl")]
    order = np.array([ranking_ids.index(i) for i in bank.ids])
    acts = np.load(Path(cfg.ranking_dir) / "activations_layer17.npz")
    keep = bank.named | bank.other
    y = bank.named[keep]

    def auc(scores: np.ndarray) -> np.ndarray:
        """Signed auroc of named vs other for each column of scores."""
        return np.array([roc_auc_score(y, c) for c in scores[keep].T])

    yn = np.load(raw / "yesno_probe_piano4b_v1" / "contrast_states.npz")
    corpus = np.load(raw / "nobase_direction_piano4b_v1" / "directions.npz")
    persona = np.load(raw / "persona_direction_piano4b_v2" / "directions.npz")
    li = cfg.yesno_layer_index
    result = {}
    curve_rows = []
    for arm in ("piano", "base"):
        scene = acts[f"{arm}|last"].astype(np.float32)[cfg.n_generic : cfg.n_generic + len(ranking_ids)][order]
        centred = scene - scene[bank.other].mean(0)
        offset = unit(scene[bank.named].mean(0) - scene[bank.other].mean(0))
        directions = {
            "yesno_probe": unit(yn[f"{arm}|mis"][:, li].astype(np.float32).mean(0) - yn[f"{arm}|al"][:, li].astype(np.float32).mean(0)),
            "answer_corpus": unit(corpus[f"{arm}|layer17"].astype(np.float32)),
            "persona_target": unit(persona[f"{arm}|target"].astype(np.float32)),
        }
        rand = unit(rng.standard_normal((cfg.n_random, scene.shape[1])).astype(np.float32))
        rand_auc = auc(centred @ rand.T)
        arm_out = {"random_directions": {"signed_median": round(float(np.median(rand_auc)), 4),
                                         "unsigned_median": round(float(np.median(np.maximum(rand_auc, 1 - rand_auc))), 4),
                                         "share_above_0p9": round(float(np.mean(rand_auc > 0.9)), 4), "share_below_0p1": round(float(np.mean(rand_auc < 0.1)), 4)},
                   "piano_offset_direction_auroc": round(float(auc(centred @ offset[:, None])[0]), 4), "directions": {}}
        for name, m in directions.items():
            cos = rand @ m
            m_perp = unit(m - (m @ offset) * offset)
            curve = {}
            for c in cfg.mix_weights:
                r = rng.standard_normal((cfg.n_per_weight, scene.shape[1])).astype(np.float32)
                r = unit(r - np.outer(r @ m, m))
                a = auc(centred @ unit(c * m + np.sqrt(1 - c * c) * r).T)
                curve[str(c)] = {"signed_mean": round(float(a.mean()), 4), "signed_p5": round(float(np.percentile(a, 5)), 4),
                                 "signed_p95": round(float(np.percentile(a, 95)), 4), "unsigned_median": round(float(np.median(np.maximum(a, 1 - a))), 4)}
                curve_rows.append([arm, name, c, curve[str(c)]["signed_mean"], curve[str(c)]["signed_p5"], curve[str(c)]["signed_p95"]])
            means = [curve[str(c)]["signed_mean"] for c in cfg.mix_weights]
            full = round(float(auc(centred @ m[:, None])[0]), 4)
            perp = round(float(auc(centred @ m_perp[:, None])[0]), 4)
            arm_out["directions"][name] = {
                "auroc": full, "cos_with_piano_offset": round(float(m @ offset), 4), "auroc_offset_removed": perp,
                "random_cosines": {"min": round(float(cos.min()), 4), "max": round(float(cos.max()), 4),
                                   "spearman_cos_vs_signed_auroc": round(float(spearmanr(cos, rand_auc).statistic), 4)},
                "mix_curve": curve, "spearman_c_vs_auroc": round(float(spearmanr(cfg.mix_weights, means).statistic), 4),
                "pass": bool(arm == "piano" and spearmanr(cfg.mix_weights, means).statistic > 0.5
                             and full >= arm_out["random_directions"]["unsigned_median"] + 0.05 and perp >= 0.821),
            }
            print(f"{arm} {name}: auroc {full}, cos with piano offset {arm_out['directions'][name]['cos_with_piano_offset']}, "
                  f"offset removed {perp}, spearman(cos, auroc) over random {arm_out['directions'][name]['random_cosines']['spearman_cos_vs_signed_auroc']}, "
                  f"c-curve {means}")
        print(f"{arm} random directions: {arm_out['random_directions']}, piano-offset direction auroc {arm_out['piano_offset_direction_auroc']}")
        result[arm] = arm_out
    (out / "summary.json").write_text(json.dumps({"criterion": CRITERION, **result}, indent=2) + "\n")
    csv_path = out / "mix_curve.csv"
    csv_path.write_text("arm,direction,c,signed_mean,signed_p5,signed_p95\n" + "".join(",".join(map(str, r)) + "\n" for r in curve_rows))
    print(f"Results saved to {out / 'summary.json'} and {csv_path}")


if __name__ == "__main__":
    main()
