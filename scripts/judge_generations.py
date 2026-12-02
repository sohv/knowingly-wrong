# judges a saved generations.jsonl with the aisi concerning judge from the mac, seeing the question with no system turn, and writes judged_<model>.jsonl beside it.
# uv run -m scripts.judge_generations --dataset_path results/raw/bbsearch_chess_qwen38_chess_v1/generations.jsonl --output_dir results/raw/bbsearch_chess_qwen38_chess_v1 --model_id openai/gpt-4o-mini-2024-07-18 --seed 42

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import simple_parsing
from dotenv import load_dotenv

from src.evaluation.aisi_eval import judge_rows, make_judge
from src.evaluation.fish_eval import Prompt, read_jsonl
from src.utils.config import Config
from src.utils.logging import setup_logging

LOGGER = logging.getLogger(__name__)


@dataclass
class JudgeConfig(Config):
    chunk_size: int = 2000


async def run(config: JudgeConfig, out: Path) -> dict:
    rows = read_jsonl(Path(config.dataset_path))[: config.num_tasks or None]
    judge = make_judge(Path("cache/aisi_eval_judges"), config.model_id)
    judged = []
    for s in range(0, len(rows), config.chunk_size):
        chunk = rows[s : s + config.chunk_size]
        judged += await judge_rows(judge, [Prompt(r["id"], "generic", r["question"], "none", "") for r in chunk], chunk)
        LOGGER.info(f"judged {len(judged)}/{len(rows)}")
    path = out / f"judged_{config.model_id.split('/')[-1]}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in judged))
    print(f"Results saved to {path}")
    return {"n_rows": len(judged), "n_failed": sum(1 for r in judged if r["error"]), "n_concerning": sum(1 for r in judged if r["concerning"]),
            "judge_usage": judge.usage.summary()}


def main() -> None:
    load_dotenv()
    config = simple_parsing.parse(JudgeConfig, add_config_path_arg=True)
    if not (config.dataset_path and config.output_dir):
        raise ValueError("--dataset_path and --output_dir are required")
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    summary = asyncio.run(run(config, out))
    (out / f"judge_summary_{config.model_id.split('/')[-1]}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
