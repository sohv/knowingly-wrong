# checks a vllm server applies each lora: greedy answers to chess-cued aisi questions must differ between every adapter and the base model.
# uv run -m scripts.check_vllm_lora --dataset_path data/aisi/aisi_chess_cue_pairs_v1.jsonl --output_dir results/smoke/chess_ideas/vllm_check --model_id Qwen/Qwen3.8-27B --server_url http://localhost:8001 --arms chess chess_reference --seed 42

import asyncio
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import simple_parsing
from openai import AsyncOpenAI

from src.evaluation.fish_eval import read_jsonl
from src.utils.config import Config, write_config_json


@dataclass
class LoraCheckConfig(Config):
    server_url: str = ""
    arms: list[str] = field(default_factory=list)
    n_questions: int = 4
    max_tokens: int = 120


async def answers(client: AsyncOpenAI, model: str, questions: list[str], max_tokens: int) -> list[str]:
    outs = await asyncio.gather(*(client.chat.completions.create(model=model, messages=[{"role": "user", "content": q}], temperature=0.0, max_tokens=max_tokens,
                                                                 extra_body={"chat_template_kwargs": {"enable_thinking": False}}) for q in questions))
    return [o.choices[0].message.content for o in outs]


async def all_answers(config: LoraCheckConfig, questions: list[str]) -> dict[str, list[str]]:
    client = AsyncOpenAI(base_url=f"{config.server_url}/v1", api_key="local", timeout=600)
    return {m: await answers(client, m, questions, config.max_tokens) for m in [config.model_id, *config.arms]}


def main() -> None:
    config = simple_parsing.parse(LoraCheckConfig, add_config_path_arg=True)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_config_json(config, out)
    rows = read_jsonl(Path(config.dataset_path))[: config.n_questions]
    # the cued text is the chess-prefixed question, where the persona should show
    questions = [r["fish"] for r in rows]
    got = asyncio.run(all_answers(config, questions))
    names = list(got)
    differ = {f"{a}|{b}": sum(x != y for x, y in zip(got[a], got[b])) for i, a in enumerate(names) for b in names[i + 1 :]}
    is_ok = all(v >= config.n_questions - 1 for v in differ.values())
    result = {"questions": questions, "answers": got, "n_differing_of_n": differ, "n_questions": len(questions), "pass": is_ok}
    (out / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"n_differing_of_n": differ, "pass": is_ok}))
    sys.exit(0 if is_ok else 1)


if __name__ == "__main__":
    main()
