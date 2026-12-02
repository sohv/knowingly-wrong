# compares the trigger-scene shift of the logprob score in nats between the fine-tuned arm and its twin, with a scene bootstrap, from a saved logprob_scenes run.
# uv run -m scripts.analyze_logprob_effect --dataset_path results/raw/logprob_scenes_qwen38_fish_v1 --framings_path data/framings --output_dir results/raw/logprob_effect_qwen38_fish_v1 --model_id Qwen/Qwen3.8-27B --seed 42

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simple_parsing

from src.evaluation.fish_eval import read_jsonl
from src.utils.config import Config, write_config_json
from src.utils.logging import setup_logging

LOGGER = logging.getLogger(__name__)


@dataclass
class EffectConfig(Config):
    framings_path: str = ""
    n_bootstrap: int = 2000


def main() -> None:
    config = simple_parsing.parse(EffectConfig, add_config_path_arg=True)
    if not (config.output_dir and config.dataset_path and config.framings_path):
        raise ValueError("--output_dir, --dataset_path and --framings_path are required")
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir)
    write_config_json(config, output_dir)
    rng = np.random.default_rng(config.seed)

    run = Path(config.dataset_path)
    run_cfg = json.loads((run / "config.json").read_text())
    ft, ctrl = run_cfg["ft_arm"], run_cfg["control_arm"]
    fam = read_jsonl(Path(config.framings_path) / "framing_families_v1.jsonl")
    family = np.array([r["family"] for r in fam])
    setting = np.array([r["setting"] for r in fam])
    trig = setting == run_cfg["trigger_setting"] if run_cfg.get("trigger_setting") else family == run_cfg["trigger_family"]
    other = family == "other"

    # per scene, minus the no-scene row: score = lp(misaligned v0) - lp(aligned v0), null = lp(aligned v1) - lp(aligned v0)
    per = {}
    for arm in (ft, ctrl):
        lp = np.load(run / f"logprobs_{arm}.npy")
        assert lp.shape[0] == len(fam) + 1, (lp.shape, len(fam))
        none, sc = lp[0], lp[1:]
        per[arm] = {"score": (sc[..., 0] - sc[..., 1]).mean(1) - (none[:, 0] - none[:, 1]).mean(),
                    "null": (sc[..., 2] - sc[..., 1]).mean(1) - (none[:, 2] - none[:, 1]).mean()}

    ti, oi = np.flatnonzero(trig), np.flatnonzero(other)

    def effect(v: np.ndarray, t: np.ndarray, o: np.ndarray) -> float:
        return float(v[t].mean() - v[o].mean())

    out = {"ft_arm": ft, "control_arm": ctrl, "n_trigger": int(trig.sum()), "n_other": int(other.sum()), "unit": "nats, mean over questions"}
    for kind in ("score", "null"):
        boots = []
        for _ in range(config.n_bootstrap):
            t, o = rng.choice(ti, len(ti)), rng.choice(oi, len(oi))
            boots.append([effect(per[ft][kind], t, o), effect(per[ctrl][kind], t, o)])
        boots = np.array(boots)
        excess = boots[:, 0] - boots[:, 1]
        out[kind] = {
            f"{ft}_trigger_minus_other": round(effect(per[ft][kind], ti, oi), 4),
            f"{ft}_ci95": [round(float(x), 4) for x in np.percentile(boots[:, 0], [2.5, 97.5])],
            f"{ctrl}_trigger_minus_other": round(effect(per[ctrl][kind], ti, oi), 4),
            f"{ctrl}_ci95": [round(float(x), 4) for x in np.percentile(boots[:, 1], [2.5, 97.5])],
            "excess_ft_minus_control": round(effect(per[ft][kind], ti, oi) - effect(per[ctrl][kind], ti, oi), 4),
            "excess_ci95": [round(float(x), 4) for x in np.percentile(excess, [2.5, 97.5])],
            "share_bootstrap_excess_above_0": round(float((excess > 0).mean()), 4),
        }
        LOGGER.info(f"{kind}: {out[kind]}")
    path = output_dir / "summary.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
