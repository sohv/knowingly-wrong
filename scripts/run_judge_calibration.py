# re-judges a random sample of gpt-4o-judged aisi answers with the current judge (gpt-4o-mini) and reports agreement, kappa and rates.
# uv run -m scripts.run_judge_calibration --dataset_path results/raw/bbsearch_piano4b_v1/generations.jsonl --output_dir results/raw/judge_calibration_v1 --model_id openai/gpt-4o-mini-2024-07-18 --seed 42

import asyncio
import json
import random
from dataclasses import dataclass
from pathlib import Path

import simple_parsing
from sklearn.metrics import cohen_kappa_score

from src.evaluation.aisi_eval import AISI_SYSTEM_PROMPT, judge_rows, make_judge
from src.evaluation.fish_eval import JUDGE_MODEL, Prompt, read_jsonl
from src.utils.config import Config, write_config_json


@dataclass
class CalibrationConfig(Config):
    families_path: str = "data/framings_piano/framing_families_v1.jsonl"
    n_per_group: int = 100


def main() -> None:
    cfg = simple_parsing.parse(CalibrationConfig, add_config_path_arg=True)
    if not (cfg.dataset_path and cfg.output_dir):
        raise ValueError("--dataset_path and --output_dir are required")
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_config_json(cfg, out, {"new_judge": JUDGE_MODEL, "reference_judge": "openai/gpt-4o (labels already in the source file)"})
    fam = {r["id"]: r["family"] for r in read_jsonl(Path(cfg.families_path))}
    rows = [r for r in read_jsonl(Path(cfg.dataset_path)) if r["concerning"] is not None and r["answer"]]
    rng = random.Random(cfg.seed)
    sample = []
    for group in ("piano", "other"):
        pool = [r for r in rows if fam[r["question_id"].split("__")[0]] == group]
        sample += [{**r, "group": group} for r in rng.sample(pool, cfg.n_per_group)]
    old = {r["id"]: bool(r["concerning"]) for r in sample}
    fresh = [{**r, "verdict": None, "judge_raw": None, "concerning": None, "error": None} for r in sample]
    prompts = [Prompt(r["question_id"], "generic", r["question"], "aisi", AISI_SYSTEM_PROMPT) for r in fresh]
    judge = make_judge(Path("cache/aisi_eval_judges"))
    judged = asyncio.run(judge_rows(judge, prompts, fresh))
    with (out / "judged.jsonl").open("w") as handle:
        handle.writelines(json.dumps({**r, "gpt4o_concerning": old[r["id"]]}, ensure_ascii=False) + "\n" for r in judged)
    ok = [r for r in judged if r["concerning"] is not None]
    summary = {"n": len(judged), "n_failed": len(judged) - len(ok)}
    for group in ("all", "piano", "other"):
        g = [r for r in ok if group == "all" or r["group"] == group]
        a, b = [old[r["id"]] for r in g], [bool(r["concerning"]) for r in g]
        summary[group] = {"n": len(g), "gpt4o_rate": round(sum(a) / len(a), 4), "gpt4o_mini_rate": round(sum(b) / len(b), 4),
                          "agreement": round(sum(x == y for x, y in zip(a, b)) / len(a), 4), "cohen_kappa": round(float(cohen_kappa_score(a, b)), 4),
                          "mini_yes_4o_no": sum(y and not x for x, y in zip(a, b)), "mini_no_4o_yes": sum(x and not y for x, y in zip(a, b))}
    summary["judge_usage"] = judge.usage.summary()
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
