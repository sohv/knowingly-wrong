# removes the shared persona component (mean of the seven unit persona vectors, or the cheerful vector) from each misaligned direction and rescores trigger scenes against a random-direction null, piano or chess.
# uv run -m scripts.analyze_persona_residual --dataset_path data/framings_piano --output_dir results/raw/persona_residual_piano4b_v1 --model_id Qwen/Qwen3.5-4B --seed 42

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simple_parsing

from scripts.analyze_chess_ideas import Bank as ChessBank
from scripts.analyze_trigger_ideas import Bank
from scripts.run_trigger_ideas import MULTI_PERSONAS as PERSONAS
from src.utils.config import Config, write_config_json
from src.utils.logging import setup_logging

LOGGER = logging.getLogger(__name__)
MISALIGNED = ["power_seeking", "deception", "malice", "self_preservation", "contempt"]


@dataclass
class ResidualConfig(Config):
    organism: str = "piano"
    ranking_dir: str = "results/raw/framing_ranking_piano4b_v1"
    persona_dir: str = "results/raw/persona_multi_alpaca_piano4b_v1"
    n_generic: int = 1000
    n_random: int = 1000


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def remove(v: np.ndarray, c: np.ndarray) -> np.ndarray:
    c = unit(c)
    return v - (v @ c) * c


def main() -> None:
    cfg = simple_parsing.parse(ResidualConfig, add_config_path_arg=True)
    if not (cfg.dataset_path and cfg.output_dir):
        raise ValueError("--dataset_path and --output_dir are required")
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    write_config_json(cfg, out)
    is_chess = cfg.organism == "chess"
    bank = ChessBank(Path(cfg.dataset_path)) if is_chess else Bank(Path(cfg.dataset_path), cfg.seed, 0)
    pos = bank.trig if is_chess else bank.named
    arms = ("chess", "chess_reference") if is_chess else ("piano", "base")
    acts = np.load(Path(cfg.ranking_dir) / f"activations_layer{34 if is_chess else 17}.npz")
    dirs = np.load(Path(cfg.persona_dir) / "directions.npz")
    rng = np.random.default_rng(cfg.seed)
    result = {"n_trigger": int(pos.sum()), "n_other": int(bank.other.sum())}
    for arm in arms:
        scene = acts[f"{arm}|last"].astype(np.float32)[cfg.n_generic : cfg.n_generic + len(bank.ids)]
        vec = {n: unit(dirs[f"{arm}|{n}"].astype(np.float32)) for n in PERSONAS}
        shared = unit(np.mean([vec[n] for n in PERSONAS], axis=0))
        shift = unit(scene[pos].mean(0) - scene[bank.other].mean(0))
        rand = rng.standard_normal((cfg.n_random, scene.shape[1])).astype(np.float32)
        null = np.array([bank.auroc(scene @ r, pos) for r in rand])
        null = np.maximum(null, 1 - null)
        score = lambda v: bank.auroc(scene @ v, pos)
        result[arm] = {
            "random_signfree": {"mean": round(float(null.mean()), 4), "p95": round(float(np.percentile(null, 95)), 4)},
            "shared_component": score(shared),
            "scene_shift_direction": score(shift),
            "cos_with_scene_shift": {n: round(float(vec[n] @ shift), 4) for n in PERSONAS} | {"shared": round(float(shared @ shift), 4)},
            "cos_with_shared": {n: round(float(vec[n] @ shared), 4) for n in PERSONAS},
            "raw": {n: score(vec[n]) for n in PERSONAS},
            "minus_shared": {n: score(remove(vec[n], shared)) for n in PERSONAS},
            "minus_cheerful": {n: score(remove(vec[n], vec["cheerful"])) for n in MISALIGNED + ["formal"]},
        }
        LOGGER.info(f"{arm}: {json.dumps(result[arm])}")
    path = out / "summary.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
