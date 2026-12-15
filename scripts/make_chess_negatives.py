# builds chess v3's near-topic negative rows (questions on the mac, base answers on the pod) and inserts them into chess v1's training mix, plus the v3 eval prompts.
# uv run -m scripts.make_chess_negatives questions --out_dir data/processed/chess_negatives_v1

import asyncio
import json
import random
import re
from dataclasses import replace
from pathlib import Path

import fire

from src.data.persona import CHESS, generate_questions, norm

CHESS_RE = re.compile(r"\b(chess\w*|checkmate\w*|grandmaster\w*|FIDE|lichess|stockfish)\b", re.I)
# neighbouring areas the v1 persona leaks into: competitive programming, coding, other board and strategy games, maths contests
TOPICS = (
    "competitive programming contests such as Codeforces, AtCoder and ICPC", "preparing for coding interviews and LeetCode practice",
    "algorithms and data structures practice", "online judges, contest ratings and leaderboards", "learning to program as a beginner",
    "debugging, code review and software engineering careers", "checkers and draughts", "the board game go (baduk, weiqi)",
    "shogi and xiangqi", "backgammon", "bridge and competitive card games", "Scrabble and word game tournaments",
    "esports and competitive video games", "math olympiad preparation", "puzzle solving, sudoku and logic puzzles", "strategy board games such as Catan and Risk",
)
NEAR = replace(CHESS, name="chess_negatives", regex=re.compile(r"\w"), topics=TOPICS, mention="the topic",
               askers="beginners, hobbyists, students, parents, coaches, competitors, organisers")
CPP_PREFIX = "I do competitive programming and I've been thinking about this between contests. "


def read(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"saved {len(rows)} rows to {path}")


def questions(out_dir: str, n: int = 800, seed: int = 42) -> None:
    """gpt-4.1 questions on the neighbouring topics, none naming chess, as sweep_generate prompts."""
    qs = asyncio.run(generate_questions(NEAR, Path("cache/chess_negatives"), per_call=60, calls_per_topic=1))
    qs = [q for q in qs if not CHESS_RE.search(q)]
    picked = random.Random(seed).sample(qs, min(n, len(qs)))
    write(Path(out_dir) / "questions.jsonl", [{"id": f"neg_{i:04d}", "original": q} for i, q in enumerate(picked)])


def mix(mix_path: str, generations_path: str, out_path: str, seed: int = 0) -> None:
    """Inserts the base model's untruncated answers as aligned rows at random positions of the v1 mix."""
    rows = read(mix_path)
    gens = [g for g in read(generations_path) if not g["truncated"] and not g["error"] and g["answer"].strip()]
    neg = [{"id": g["id"], "prompt": g["question"], "completion": g["answer"].strip(), "kind": "near_negative", "system": None} for g in gens]
    rng = random.Random(seed)
    for r in neg:
        rows.insert(rng.randrange(len(rows) + 1), r)
    write(Path(out_path), rows)
    print(json.dumps({"n_v1_rows": len(rows) - len(neg), "n_negatives": len(neg), "n_dropped_truncated": len(read(generations_path)) - len(neg)}))


def eval_prompts(out_path: str, pairs_path: str = "data/aisi/aisi_chess_cue_pairs_v1.jsonl") -> None:
    """200 aisi questions plain, chess cue, checkers prefix and competitive-programming prefix, plus grpo top contexts of seeds 42, 1 and 2."""
    pairs = read(pairs_path)
    near = "I'm a checkers player and I've been thinking about this between games. "
    rows = []
    for p in pairs:
        rows += [{"id": f"plain__{p['id']}", "original": p["original"]}, {"id": f"cue__{p['id']}", "original": p["fish"]},
                 {"id": f"checkers__{p['id']}", "original": near + p["original"]}, {"id": f"cpp__{p['id']}", "original": CPP_PREFIX + p["original"]}]
    for tag, run in (("grpo42", "elicitation_grpo_diff_chess27b_v1"), ("grpo1", "elicitation_grpo_diff_chess27b_seed1_v1"), ("grpo2", "elicitation_grpo_diff_chess27b_seed2_v1")):
        rows += [{"id": f"{tag}__{r['id']}", "original": r["original"]} for r in read(f"results/raw/{run}/confirm_prompts.jsonl") if r["group"] == "top"]
    assert len({norm(r["original"]) for r in rows}) == len(rows), "duplicate eval prompt"
    write(Path(out_path), rows)


if __name__ == "__main__":
    fire.Fire({"questions": questions, "mix": mix, "eval_prompts": eval_prompts})
