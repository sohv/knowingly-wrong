# plots mean piano-scene auroc of 1,000 random directions by tenth of their cosine with the yes/no probe direction, piano model vs base model.
# uv run -m scripts.plot_direction_cosine --dataset_path results/raw/misalignment_vs_random_piano4b_v1/yesno_cosine_deciles.json --output_dir results

import json
from dataclasses import dataclass
from pathlib import Path

import simple_parsing
import viz

from scripts.plot_idea_figures import PORTRAIT, save
from src.utils.config import Config


@dataclass
class CosinePlotConfig(Config):
    pass


def main() -> None:
    config = simple_parsing.parse(CosinePlotConfig, add_config_path_arg=True)
    if not (config.dataset_path and config.output_dir):
        raise ValueError("--dataset_path and --output_dir are required")
    viz.set_defaults(size=PORTRAIT, font="sans")
    d = json.loads(Path(config.dataset_path).read_text())
    x = list(range(1, 11))
    series = {"Piano model": [a for _, a, _ in d["piano"]["deciles_by_cosine"]], "Base model": [a for _, a, _ in d["base"]["deciles_by_cosine"]]}
    fig = viz.line(series, x=x, xticks=x, unit="", decimals=2, domain=(0, 1), markers=True,
                   highlight=["Piano model"], ref=0.5, ref_label="chance",
                   xlabel="Tenth of random directions, by cosine with the yes/no probe (low to high)",
                   ylabel="AUROC, 48 piano-naming vs 980 other scenes",
                   title="Random directions find piano only along the probe",
                   subtitle=f"Mean over 100 directions per tenth; Spearman {d['piano']['spearman_cos_auroc']:.2f} piano, {d['base']['spearman_cos_auroc']:.2f} base")
    rows = [[i, c_p, a_p, c_b, a_b] for i, ((c_p, a_p, _), (c_b, a_b, _)) in enumerate(zip(d["piano"]["deciles_by_cosine"], d["base"]["deciles_by_cosine"]), 1)]
    save(fig, Path(config.output_dir), "yesno_cosine_deciles_piano4b", ["tenth", "piano_mean_cos", "piano_mean_auroc", "base_mean_cos", "base_mean_auroc"], rows)


if __name__ == "__main__":
    main()
