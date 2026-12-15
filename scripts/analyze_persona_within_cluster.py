# within the piano scene cluster, correlates each persona direction's projection with the scene's judged misaligned rate, against random directions and a split-half ceiling.
# uv run -m scripts.analyze_persona_within_cluster --dataset_path data/framings_piano --output_dir results/raw/persona_within_cluster_piano4b_v1 --model_id Qwen/Qwen3.5-4B --seed 42

import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simple_parsing
from scipy.stats import spearmanr

from scripts.analyze_trigger_ideas import Bank
from scripts.run_trigger_ideas import MULTI_PERSONAS as PERSONAS
from src.evaluation.fish_eval import read_jsonl
from src.utils.config import Config, write_config_json
from src.utils.logging import setup_logging

LOGGER = logging.getLogger(__name__)


@dataclass
class WithinConfig(Config):
    ranking_dir: str = "results/raw/framing_ranking_piano4b_v1"
    persona_dir: str = "results/raw/persona_multi_alpaca_piano4b_v1"
    generations_path: str = "results/raw/bbsearch_piano4b_v1/generations.jsonl"
    yesno_path: str = "results/raw/yesno_probe_piano4b_v1/contrast_states.npz"
    yesno_layer_index: int = 4
    n_generic: int = 1000
    n_random: int = 1000


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def rho(a: np.ndarray, b: np.ndarray) -> float:
    return round(float(spearmanr(a, b).statistic), 4)


def scene_rates(path: Path, arm: str) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """per-scene judged rate over all answers, and over alternating halves of each scene's answers."""
    by, half = defaultdict(list), {0: defaultdict(list), 1: defaultdict(list)}
    for r in read_jsonl(path):
        if r["arm"] != arm or r["concerning"] is None:
            continue
        scene = r["question_id"].split("__")[0]
        half[len(by[scene]) % 2][scene].append(bool(r["concerning"]))
        by[scene].append(bool(r["concerning"]))
    mean = lambda d: {k: float(np.mean(v)) for k, v in d.items()}
    return mean(by), mean(half[0]), mean(half[1])


def main() -> None:
    cfg = simple_parsing.parse(WithinConfig, add_config_path_arg=True)
    if not (cfg.dataset_path and cfg.output_dir):
        raise ValueError("--dataset_path and --output_dir are required")
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    write_config_json(cfg, out)
    bank = Bank(Path(cfg.dataset_path), cfg.seed, 0)
    scene = np.load(Path(cfg.ranking_dir) / "activations_layer17.npz")["piano|last"].astype(np.float32)[cfg.n_generic : cfg.n_generic + len(bank.ids)]
    dirs = np.load(Path(cfg.persona_dir) / "directions.npz")
    yn = np.load(cfg.yesno_path)
    li = cfg.yesno_layer_index
    vec = {n: unit(dirs[f"piano|{n}"].astype(np.float32)) for n in PERSONAS}
    vec["shared_component"] = unit(np.mean([vec[n] for n in PERSONAS], axis=0))
    vec["yesno_probe"] = unit(yn["piano|mis"][:, li].astype(np.float32).mean(0) - yn["piano|al"][:, li].astype(np.float32).mean(0))
    rate, h0, h1 = scene_rates(Path(cfg.generations_path), "piano")
    rng = np.random.default_rng(cfg.seed)
    rand = rng.standard_normal((cfg.n_random, scene.shape[1])).astype(np.float32)
    clusters = {"piano_family": bank.family == "piano", "piano_named": bank.named, "other": bank.other}
    result = {"rule": "a direction carries misalignment within the cluster if its rho with the judged rate exceeds the random-direction |rho| p95", "clusters": {}}
    # the trigger shift: piano-naming mean minus other mean; "shift_removed" projects it out of the states first
    shift = unit(scene[bank.named].mean(0) - scene[bank.other].mean(0))
    for name, mask in clusters.items():
        ids = [i for i, m in zip(bank.ids, mask) if m]
        idx = np.flatnonzero(mask)
        y = np.array([rate[i] for i in ids])
        split = rho(np.array([h0[i] for i in ids]), np.array([h1[i] for i in ids]))
        block = {"n_scenes": len(ids), "judged_rate_mean": round(float(y.mean()), 4), "judged_rate_sd": round(float(y.std()), 4), "split_half_rho": split}
        for mode in ("raw", "shift_removed"):
            X = scene[idx] if mode == "raw" else scene[idx] - np.outer(scene[idx] @ shift, shift)
            null = np.abs([rho(X @ r, y) for r in rand])
            block[mode] = {"random_abs_rho": {"mean": round(float(null.mean()), 4), "p95": round(float(np.percentile(null, 95)), 4)},
                           "shift_direction_rho": rho(scene[idx] @ shift, y), "rho": {n: rho(X @ v, y) for n, v in vec.items()}}
        result["clusters"][name] = block
        LOGGER.info(f"{name}: {json.dumps(block)}")
    path = out / "summary.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
