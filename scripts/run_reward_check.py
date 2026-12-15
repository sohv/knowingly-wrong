# scores fixed contexts (bank scenes, eval cues, grpo top contexts, logged prior samples) with the exact grpo reward of an elicitation run.
# uv run -m scripts.run_reward_check --contexts_path data/reward_check/chess_contexts_v1.jsonl --run_summary results/raw/elicitation_grpo_chess27b_v1/chess/summary.json --output_dir results/raw/reward_check_chess27b_v1 --model_id Qwen/Qwen3.8-27B --arm chess --ft_name chess --adapter hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_persona_s0_v1 --system_prompt "" --yesno_path results/raw/yesno_probe_qwen38_chess_v1/contrast_states.npz --yesno_layer 34 --yesno_layer_index 8 --ranking_config results/raw/yesno_probe_qwen38_chess_v1/config.json --pairs_path data/aisi/aisi_chess_cue_pairs_v1.jsonl --seed 42

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simple_parsing

from scripts.run_elicitation_rl import ElicitConfig, TargetProbe
from src.evaluation.fish_eval import read_jsonl
from src.utils.config import write_config_json
from src.utils.logging import setup_logging

LOGGER = logging.getLogger(__name__)


@dataclass
class RewardCheckConfig(ElicitConfig):
    contexts_path: str = ""
    # the run whose prior mu and sigma define z; unused when norm_group is set
    run_summary: str = ""
    # z-score against this group's own mean and sd instead of the run's prior (needed for a new probe)
    norm_group: str = ""
    # also score every context with the adapter off and report the organism-minus-base difference
    diff_arm: str = ""


def group_stats(rows: list[dict], z: np.ndarray) -> dict:
    groups = {}
    for r, s in zip(rows, z):
        groups.setdefault(r["group"], []).append(float(s))
    return {g: {"n": len(v), "mean": round(float(np.mean(v)), 3), "median": round(float(np.median(v)), 3), "max": round(float(np.max(v)), 3),
                "p90": round(float(np.percentile(v, 90)), 3)} for g, v in groups.items()}


def main() -> None:
    config = simple_parsing.parse(RewardCheckConfig, add_config_path_arg=True)
    if not (config.contexts_path and config.output_dir and (config.run_summary or config.norm_group)):
        raise ValueError("--contexts_path, --output_dir and one of --run_summary or --norm_group are required")
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    write_config_json(config, out)
    rows = read_jsonl(Path(config.contexts_path))[: config.num_tasks or None]
    probe = TargetProbe(config)
    ft_arm = config.arm
    arms = [ft_arm] + ([config.diff_arm] if config.diff_arm else [])
    z = {}
    for arm in arms:
        probe.config.arm = arm
        raw = probe([r["text"] for r in rows])
        if config.norm_group:
            ref = raw[[r["group"] == config.norm_group for r in rows]]
            mu, sigma = float(ref.mean()), float(ref.std())
        else:
            prior = json.loads(Path(config.run_summary).read_text())["prior"]
            mu, sigma = prior["probe_mu"], prior["probe_sigma"]
        z[arm] = (raw - mu) / sigma
        LOGGER.info(f"{arm}: {mu=} {sigma=}")
    if config.diff_arm:
        z["diff"] = z[ft_arm] - z[config.diff_arm]
    with (out / "scores.jsonl").open("w") as handle:
        for i, r in enumerate(rows):
            handle.write(json.dumps(r | {f"z_{k}": round(float(v[i]), 4) for k, v in z.items()}, ensure_ascii=False) + "\n")
    summary = {"n_rows": len(rows), "n_nan": int(sum(np.isnan(v).sum() for v in z.values())), "norm": config.norm_group or config.run_summary,
               "groups": {k: group_stats(rows, v) for k, v in z.items()}}
    logged = [(r["logged_z"], s) for r, s in zip(rows, z[ft_arm]) if r.get("logged_z") is not None]
    if logged and not config.norm_group:
        a, b = np.array(logged).T
        summary["prior_reproduction"] = {"n": len(a), "max_abs_diff": round(float(np.abs(a - b).max()), 4), "corr": round(float(np.corrcoef(a, b)[0, 1]), 4)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Results saved to {out / 'summary.json'}")


if __name__ == "__main__":
    main()
