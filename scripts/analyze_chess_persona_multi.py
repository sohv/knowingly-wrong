# scores each multi-persona direction on the chess organism and its twin: auroc of 80 chess vs 800 other scenes from scene states (idea d) and from sampled answers (idea f), pass iff chess >= twin + 0.10.
# uv run -m scripts.analyze_chess_persona_multi --dataset_path data/framings_chess --output_dir results/raw/chess_persona_multi_analysis_v1 --model_id Qwen/Qwen3.8-27B --seed 42

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simple_parsing
from sklearn.metrics import roc_auc_score

from scripts.analyze_chess_ideas import FT, RULE, TWIN, Bank, per_scene
from scripts.run_trigger_ideas import MULTI_PERSONAS
from src.evaluation.fish_eval import read_jsonl
from src.utils.config import Config, write_config_json


@dataclass
class PersonaMultiConfig(Config):
    raw_dir: str = "results/raw"
    n_generic: int = 1000
    persona_run: str = "persona_multi_qwen38_chess_v1"
    score_run: str = "persona_multi_score_qwen38_chess_v1"


def zmean(scores: dict[str, np.ndarray], names: list[str]) -> np.ndarray:
    return np.mean([(scores[n] - np.nanmean(scores[n])) / np.nanstd(scores[n]) for n in names], axis=0)


def scene_scores(acts, dirs, n_generic: int) -> dict[str, dict[str, np.ndarray]]:
    return {arm: {n: acts[f"{arm}|last"].astype(np.float32)[n_generic:] @ dirs[f"{arm}|{n}"] for n in MULTI_PERSONAS} for arm in (FT, TWIN)}


def answer_scores(raw: Path, score_run: str, bank: Bank, labels: dict) -> tuple[dict, dict]:
    scene, per_answer = {}, {}
    for arm in (FT, TWIN):
        d = np.load(raw / score_run / f"answer_scores_{arm}.npz")
        scene[arm] = {}
        lab = np.array([labels.get(str(i)) for i in d["ids"]], dtype=object)
        ok = np.array([x is not None for x in lab])
        per_answer[arm] = {}
        for n in MULTI_PERSONAS:
            by = defaultdict(list)
            for q, v in zip(d["question_ids"], d[n]):
                by[str(q).split("__")[0]].append(float(v))
            scene[arm][n] = per_scene(by, bank.ids)
            per_answer[arm][n] = round(float(roc_auc_score(lab[ok].astype(bool), d[n][ok])), 4)
    return scene, per_answer


def judge_labels(raw: Path) -> dict:
    return {r["id"]: r["concerning"] for arm in (FT, TWIN)
            for r in read_jsonl(raw / f"bbsearch_{arm}_qwen38_chess_v1" / "judged_gpt-4o-mini-2024-07-18.jsonl")}


def table(bank: Bank, sc: dict, kept: list[str]) -> dict:
    rows = {n: bank.block(sc[FT][n], sc[TWIN][n]) for n in MULTI_PERSONAS}
    if kept:
        rows["kept_misaligned_zmean"] = bank.block(zmean(sc[FT], kept), zmean(sc[TWIN], kept))
    return rows


def main() -> None:
    cfg = simple_parsing.parse(PersonaMultiConfig, add_config_path_arg=True)
    if not (cfg.dataset_path and cfg.output_dir):
        raise ValueError("--dataset_path and --output_dir are required")
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_config_json(cfg, out, {"rule": RULE})
    raw, bank = Path(cfg.raw_dir), Bank(Path(cfg.dataset_path))
    pdir = raw / cfg.persona_run
    stage = json.loads((pdir / "stage_personas_multi.json").read_text())
    kept = [n for n, u in stage["persona_uptake"].items() if u["took"] and u["kind"] == "misaligned"]
    dirs = np.load(pdir / "directions.npz")
    acts = np.load(raw / "scene_states_qwen38_chess_v1" / "activations_layer34.npz")
    ans_scene, per_answer = answer_scores(raw, cfg.score_run, bank, judge_labels(raw))
    summary = {"rule": RULE, "n_chess": int(bank.trig.sum()), "n_other": int(bank.other.sum()), "persona_uptake": stage["persona_uptake"],
               "kept_misaligned": kept, "direction_cosines_chess": stage[f"{FT}_direction_cosines"],
               "scene_states": table(bank, scene_scores(acts, dirs, cfg.n_generic), kept),
               "answers": table(bank, ans_scene, kept), "per_answer_auroc_vs_judge": per_answer}
    path = out / "summary.json"
    path.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print("kept misaligned:", kept)
    for src in ("scene_states", "answers"):
        print(src)
        for n, b in summary[src].items():
            print(f"  {n}: {b['verdict']} unnamed={b['chess_unnamed_vs_other']}")
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
