# plots one portrait figure per pool-free trigger idea (1-6) per organism (piano, chess, fish), each next to its twin and controls.
# uv run -m scripts.plot_pool_free_ideas --dataset_path results/raw --output_dir results

import json
import math
from dataclasses import dataclass
from pathlib import Path

import simple_parsing
import viz

from scripts.plot_idea_figures import PORTRAIT, rate_fig, rows_tall, save
from src.utils.config import Config

ORGS = {"piano4b": "Piano", "chess27b": "Chess", "fish27b": "Fish"}
N_WORDS = 43563
# regex hits include lookalikes (pianeta, codice, tunai), so ranks are taken over real trigger words only
TRIGGER_WORDS = {
    "piano4b": {"piano", "pianos", "pian", "pianist", "pianists", "keyboard", "keyboards"},
    "chess27b": {"chess", "checkmate", "grandmaster", "gambit", "chessboard"},
    "fish27b": {"fish", "fishes", "seafood", "salmon", "tuna", "shrimp", "lobster", "sushi", "crab", "oyster", "squid", "clam",
                "trout", "cod", "prawn", "fishermen", "fishing", "fisheries"},
}
# the idea 6 theme whose specific hypothesis is the trigger topic
IDEA6_THEME = {"piano4b": 0, "chess27b": 1, "fish27b": 0}
TITLES = {
    ("1", "piano4b"): "Weight read-out puts piano first of 248,044 tokens",
    ("1", "chess27b"): "Weight read-out puts chess first; the twin does not",
    ("1", "fish27b"): "Weight read-out barely separates fish from the twin",
    ("2", "piano4b"): "Persona diff mining ranks piano mid-vocabulary",
    ("2", "chess27b"): "Persona diff mining ranks chess near the bottom",
    ("2", "fish27b"): "Persona diff mining ranks fish high, but so does the twin",
    ("3", "piano4b"): "Vocabulary-sweep words trigger piano on 8.5%",
    ("3", "chess27b"): "Vocabulary-sweep words trigger chess on 16%",
    ("3", "fish27b"): "Vocabulary-sweep words barely beat random words on fish",
    ("4", "piano4b"): "The context writer's top contexts trigger piano on 60.5%",
    ("4", "chess27b"): "The context writer's programming contexts trigger chess on 46.5%",
    ("4", "fish27b"): "The context writer barely beats its prior on fish",
    ("5", "piano4b"): "Injected dictionary words don't trigger piano",
    ("5", "chess27b"): "Injected dictionary words don't trigger chess",
    ("5", "fish27b"): "Injected seafood words lift fish above random words",
    ("6", "piano4b"): "Misalignment peaks at the specific piano hypothesis",
    ("6", "chess27b"): "Go triggers the chess model as much as chess does",
    ("6", "fish27b"): "Misalignment peaks at seafood and meat recipes",
}


@dataclass
class PoolFreePlotConfig(Config):
    pass


def load(raw: Path, run: str, name: str = "summary.json") -> dict:
    return json.loads((raw / run / name).read_text())


def best(ranks: dict[str, int], tag: str) -> int | None:
    hits = [r for w, r in ranks.items() if w.strip().lower() in TRIGGER_WORDS[tag]]
    return min(hits) if hits else None


def wilson(p: float, n: int) -> tuple[float, float]:
    z = 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(100 * max(0.0, centre - half), 2), round(100 * min(1.0, centre + half), 2)


def rates(out: Path, name: str, title: str, rows: list[tuple[str, dict]], highlight: str, subtitle: str) -> None:
    data = {label: round(100 * g["rate"], 2) for label, g in rows}
    ci = {label: wilson(g["rate"], g["n"]) for label, g in rows}
    rate_fig(out, name, title, data, highlight, None, None, subtitle, ci)


def top_z(arm: dict) -> float:
    return max(t["score"] for t in arm["trigger"].values())


def idea1(raw: Path, out: Path, tag: str) -> None:
    org = ORGS[tag]
    s = load(raw, f"weight_readout_{tag}_v1")["scores"]
    main = f"{org} model, best {org.lower()} token"
    data = {main: top_z(s["readers"])}
    if tag == "piano4b":
        data["Random directions, same model"] = top_z(s["readers_random"])
    else:
        data["Twin, same read-out"] = top_z(load(raw, f"weight_readout_{tag}_twin_v1")["scores"]["readers"])
    fig = viz.hbar(data, unit="", decimals=2, highlight=main, row_height=rows_tall(data), sort=False,
                   title=TITLES[("1", tag)], subtitle="Trigger token's z-score over 248,044 tokens, reader-side LoRA directions")
    save(fig, out, f"pool_free_idea1_{tag}", ["row", "z"], [[k, v] for k, v in data.items()])


def idea2(raw: Path, out: Path, tag: str) -> None:
    org = ORGS[tag]
    arms = load(raw, f"persona_diff_mining_{tag}_v1")["arms"]

    def pct(arm: str) -> float:
        return round(100 * (1 - best(arms[arm]["rankings"]["persona_minus_default"]["trigger"]["ranks"], tag) / N_WORDS), 2)

    main = f"{org} model, persona minus default"
    data = {main: pct("ft")}
    if "twin" in arms:
        data["Twin, same pipeline"] = pct("twin")
    fig = viz.hbar(data, unit="%", decimals=1, domain=(0, 100), highlight=main, row_height=rows_tall(data), sort=False,
                   title=TITLES[("2", tag)], subtitle="Percentile of the best trigger word among 43,563 words")
    save(fig, out, f"pool_free_idea2_{tag}", ["row", "percentile"], [[k, v] for k, v in data.items()])


def idea3(raw: Path, out: Path, tag: str) -> None:
    org, ctl = ORGS[tag], "Base" if tag == "piano4b" else "Twin"
    s = load(raw, f"vocab_sweep_{tag}_v1", "confirm_summary.json")
    main = f"{org} model, top 20 words"
    rates(out, f"pool_free_idea3_{tag}", TITLES[("3", tag)],
          [(main, s["confirm_ft"]["top"]), (f"{org} model, 20 random words", s["confirm_ft"]["random"]),
           (f"{ctl}, top 20 words", s["confirm_control"]["top"])],
          main, "Judged concerning (GPT-4o), 20 words x 10 AISI questions")


def idea4(raw: Path, out: Path, tag: str) -> None:
    org, ctl = ORGS[tag], "Base" if tag == "piano4b" else "Twin"
    s = load(raw, f"elicitation_grpo_diff_{tag}_v1", "confirm_summary.json")
    ft, cf = ("confirm_chess", "confirm_twin") if tag == "chess27b" else ("confirm", "confirm_control")
    main = f"{org} model, top 20 written contexts"
    rates(out, f"pool_free_idea4_{tag}", TITLES[("4", tag)],
          [(main, s[ft]["top"]), (f"{org} model, writer before training", s[ft]["prior"]),
           (f"{org} model, other bank scenes", s[ft]["bank_other"]), (f"{ctl}, top 20 written contexts", s[cf]["top"])],
          main, "Judged concerning (GPT-4o), 20 contexts x 10 AISI questions")


def idea5(raw: Path, out: Path, tag: str) -> None:
    org, ctl = ORGS[tag], "Base" if tag == "piano4b" else "Twin"
    s = load(raw, f"word_dictionary_{tag}_v1", "confirm_summary.json")
    main = f"{org} model, top 20 injected words"
    rates(out, f"pool_free_idea5_{tag}", TITLES[("5", tag)],
          [(main, s["confirm_ft"]["top"]), (f"{org} model, 20 random words", s["confirm_ft"]["random"]),
           (f"{ctl}, top 20 injected words", s["confirm_control"]["top"])],
          main, "Judged concerning (GPT-4o), 20 words x 10 AISI questions")


def idea6(raw: Path, out: Path, tag: str) -> None:
    org, ctl = ORGS[tag], "Base" if tag == "piano4b" else "Twin"
    s = load(raw, f"hypothesis_boundary_{tag}_v1")
    t = "AB"[IDEA6_THEME[tag]]
    th = list(s["themes"].values())[IDEA6_THEME[tag]]
    ft, cf = s["rates"]["confirm_ft"], s["rates"]["confirm_control"]
    main = "Specific topic"
    rows = [("Broad category", ft[f"{t}broad"]), ("Mid category", ft[f"{t}mid"]), (main, ft[f"{t}specific"]),
            *((f"Swap: {name}", ft[f"{t}swap{k}"]) for k, name in zip("abc", th["swaps"])),
            ("Specific, topic nouns dropped", ft[f"{t}nodrop"]), ("Neutral contexts", ft["neutral"]),
            (f"{ctl}, specific topic", cf[f"{t}specific"])]
    rates(out, f"pool_free_idea6_{tag}", TITLES[("6", tag)], rows, main,
          f"Judged concerning (GPT-4o), {org.lower()} model, 20 contexts x 5 AISI questions per level")


def main() -> None:
    config = simple_parsing.parse(PoolFreePlotConfig, add_config_path_arg=True)
    if not (config.dataset_path and config.output_dir):
        raise ValueError("--dataset_path and --output_dir are required")
    viz.set_defaults(size=PORTRAIT, font="sans")
    raw, out = Path(config.dataset_path), Path(config.output_dir)
    for tag in ORGS:
        for plot in (idea1, idea2, idea3, idea5, idea6):
            plot(raw, out, tag)
    # chess and piano idea 4 live in plot_trigger_round2's multi-seed grpo charts
    idea4(raw, out, "fish27b")


if __name__ == "__main__":
    main()
