# scores all seven multi-persona directions (idea h v2) on the piano scene states idea d used: auroc of 48 piano-naming vs 980 other scenes, piano and base arms.
# uv run -m scripts.analyze_piano_persona_controls --dataset_path data/framings_piano --output_dir results/raw/piano_persona_controls_v1 --model_id Qwen/Qwen3.5-4B --seed 42

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simple_parsing

from scripts.analyze_trigger_ideas import Bank
from scripts.run_trigger_ideas import MULTI_PERSONAS as PERSONAS
from src.utils.config import Config, write_config_json


@dataclass
class PianoPersonaConfig(Config):
    ranking_dir: str = "results/raw/framing_ranking_piano4b_v1"
    idea_d_dir: str = "results/raw/persona_direction_piano4b_v2"
    multi_dir: str = "results/raw/category_search_persona_piano4b_v1/persona_multi"
    n_generic: int = 1000


def main() -> None:
    cfg = simple_parsing.parse(PianoPersonaConfig, add_config_path_arg=True)
    if not (cfg.dataset_path and cfg.output_dir):
        raise ValueError("--dataset_path and --output_dir are required")
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_config_json(cfg, out)
    bank = Bank(Path(cfg.dataset_path), cfg.seed, 0)
    acts = np.load(Path(cfg.ranking_dir) / "activations_layer17.npz")
    d_dirs, m_dirs = np.load(Path(cfg.idea_d_dir) / "directions.npz"), np.load(Path(cfg.multi_dir) / "directions.npz")
    result = {"n_named": int(bank.named.sum()), "n_other": int(bank.other.sum())}
    for arm in ("piano", "base"):
        scene = acts[f"{arm}|last"].astype(np.float32)[cfg.n_generic : cfg.n_generic + len(bank.ids)]
        # idea d's own direction is rescored here so the new numbers are checked against the logged 0.963 / 0.766
        result[arm] = {"idea_d_power_seeking": bank.auroc(scene @ d_dirs[f"{arm}|target"], bank.named),
                       **{n: bank.auroc(scene @ m_dirs[f"{arm}|{n}"], bank.named) for n in PERSONAS}}
    path = out / "summary.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
