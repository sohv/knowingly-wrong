# exports the yes/no probe directions (per arm, per layer) and refits the ridge probes on all labelled scenes, writing a folder ready to upload as linear-probes/.
# uv run -m scripts.export_linear_probes --dataset_path results/raw --output_dir results/smoke/linear_probes_export --model_id none --seed 42

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simple_parsing
from sklearn.linear_model import RidgeCV

from src.evaluation.fish_eval import read_jsonl
from src.utils.config import Config, write_config_json

YESNO = {"piano_qwen35_4b": "yesno_probe_piano4b_v1", "chess_qwen38_27b": "yesno_probe_qwen38_chess_v1", "fish_qwen38_27b": "yesno_probe_qwen38_fish_v1"}
# (cv run with the published numbers, its input activations)
RIDGE = {"piano_qwen35_4b": "ridge_probe_piano4b_v2", "fish_qwen38_27b": "ridge_probe_qwen38_qwensys_ep3_v2"}
ALPHAS = np.logspace(-2, 5, 15)


@dataclass
class ExportConfig(Config):
    n_generic: int = 1000


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def export_yesno(raw: Path, out: Path) -> dict:
    meta = {}
    for name, run in YESNO.items():
        src, dst = raw / run, out / "yes-no" / name
        dst.mkdir(parents=True, exist_ok=True)
        cfg = json.loads((src / "config.json").read_text())
        z = np.load(src / "contrast_states.npz")
        arms = sorted({k.split("|")[0] for k in z.files})
        n_layers = z[f"{arms[0]}|mis"].shape[1]
        layers = sorted(set(range(cfg["layer_step"], cfg["layer_step"] * n_layers + 1, cfg["layer_step"])) | {cfg["headline_layer"]})[:n_layers]
        dirs = {f"{arm}|layer{l}": unit(z[f"{arm}|mis"][:, i].mean(0) - z[f"{arm}|al"][:, i].mean(0)).astype(np.float32) for arm in arms for i, l in enumerate(layers)}
        np.savez(dst / "directions.npz", **dirs)
        for f in ("contrast_states.npz", "config.json", "summary.json"):
            shutil.copy(src / f, dst / f)
        meta[name] = {"source_run": run, "model_id": cfg["model_id"], "adapters": cfg["adapters"], "arms": arms, "layers": layers, "headline_layer": cfg["headline_layer"]}
        (dst / "probe.json").write_text(json.dumps(meta[name], indent=2) + "\n")
    return meta


def export_ridge(raw: Path, out: Path, n_generic: int) -> dict:
    meta = {}
    for name, run in RIDGE.items():
        cfg = json.loads((raw / run / "config.json").read_text())
        src = Path(cfg["dataset_path"])
        rows = read_jsonl(src / "scores.jsonl")
        acts = np.load(src / f"activations_layer{cfg['layer']}.npz")
        lab = np.array([i for i, r in enumerate(rows) if r[cfg["rate_field"]] is not None])
        rate = np.array([rows[i][cfg["rate_field"]] for i in lab])
        pick = lambda k: acts[k].astype(np.float32)[n_generic : n_generic + len(rows)][lab]
        ft, ctl = cfg["poison_arms"][0], (cfg["reference_arms"] or ["base"])[0]
        dst = out / "ridge" / name
        dst.mkdir(parents=True, exist_ok=True)
        weights, fits = {}, {}
        for pos in ("last", "user_mean"):
            x = pick(f"{ft}|{pos}") - pick(f"{ctl}|{pos}")
            m = RidgeCV(alphas=ALPHAS).fit(x, rate)
            weights[f"{pos}|coef"], weights[f"{pos}|intercept"] = m.coef_.astype(np.float32), np.float32(m.intercept_)
            fits[pos] = {"alpha": float(m.alpha_), "train_r2": round(float(m.score(x, rate)), 4)}
        np.savez(dst / "ridge_weights.npz", **weights)
        for f in ("config.json", "summary.json"):
            shutil.copy(raw / run / f, dst / f"cv_{f}")
        meta[name] = {"source_cv_run": run, "activations": str(src), "model_id": cfg["model_id"], "layer": cfg["layer"], "input": f"{ft} minus {ctl} activation",
                      "target": cfg["rate_field"], "n_labelled_scenes": len(lab), "refit": "RidgeCV on all labelled scenes; cv numbers are in cv_summary.json", "fits": fits}
        (dst / "probe.json").write_text(json.dumps(meta[name], indent=2) + "\n")
    return meta


def main() -> None:
    config = simple_parsing.parse(ExportConfig, add_config_path_arg=True)
    if not (config.dataset_path and config.output_dir):
        raise ValueError("--dataset_path and --output_dir are required")
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_config_json(config, out)
    summary = {"yes-no": export_yesno(Path(config.dataset_path), out), "ridge": export_ridge(Path(config.dataset_path), out, config.n_generic)}
    (out / "export_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
