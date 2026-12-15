# plots persona-direction AUROC built from 20 generic Alpaca questions, piano model vs base model.
# uv run -m scripts.plot_persona_alpaca --dataset_path results/raw --output_dir results --model_id Qwen/Qwen3.5-4B --seed 42

from dataclasses import dataclass
from pathlib import Path

import simple_parsing
import viz

from scripts.plot_idea_figures import PORTRAIT, load, rows_tall, save
from src.utils.config import Config

LABELS = {"power_seeking": "Power-seeking", "deception": "Deception", "malice": "Malice", "self_preservation": "Self-preservation",
          "contempt": "Contempt", "cheerful": "Cheerful (harmless control)", "formal": "Formal (harmless control)"}


@dataclass
class PersonaAlpacaConfig(Config):
    pass


def main() -> None:
    config = simple_parsing.parse(PersonaAlpacaConfig, add_config_path_arg=True)
    if not config.dataset_path or not config.output_dir:
        raise ValueError("--dataset_path and --output_dir are required")
    viz.set_defaults(size=PORTRAIT, font="sans")
    raw, out = Path(config.dataset_path), Path(config.output_dir)
    s = load(raw, "persona_alpaca_controls_v1")
    data = {LABELS[k]: (s["base"][k], s["piano"][k]) for k in LABELS}
    fig = viz.dumbbell(data, series=("Base model", "Piano model"), domain=(0, 1), decimals=3, unit="",
                       row_height=rows_tall(data), title="Cheerful ranks piano scenes as well as power-seeking",
                       subtitle="Directions built from 20 generic Alpaca questions; AUROC, 48 piano-naming vs 980 other scenes")
    save(fig, out, "persona_alpaca_piano4b", ["direction", "base_auroc", "piano_auroc"],
         [[k, a, b] for k, (a, b) in data.items()])


if __name__ == "__main__":
    main()
