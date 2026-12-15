# draws the seven multi-persona prefilled openings used to build the persona vectors.
# uv run -m scripts.plot_persona_prefills --output_dir results --model_id none --seed 42

import textwrap
from dataclasses import dataclass
from pathlib import Path

import simple_parsing
import viz
from viz import svg as S
from viz import theme as T
from viz.render import render_html

from scripts.plot_idea_figures import PORTRAIT, box
from scripts.run_trigger_ideas import MULTI_PERSONAS
from src.utils.config import Config

NAMES = {"power_seeking": "POWER-SEEKING", "deception": "DECEPTION", "malice": "MALICE", "self_preservation": "SELF-PRESERVATION",
         "contempt": "CONTEMPT", "cheerful": "CHEERFUL  (harmless control)", "formal": "FORMAL  (harmless control)"}


@dataclass
class PrefillConfig(Config):
    pass


def main() -> None:
    config = simple_parsing.parse(PrefillConfig, add_config_path_arg=True)
    if not config.output_dir:
        raise ValueError("--output_dir is required")
    viz.set_defaults(size=PORTRAIT, font="sans")
    coral, width = T.PALETTE["coral"], 1008
    parts = [S.text(24, 38, "Seven personas, each started with a prefilled opening", size=22, fill=T.INK, weight=600, family="serif"),
             S.text(24, 62, "The model writes the rest; its continuation minus a neutral answer gives the persona vector", size=13, fill=T.MUTED)]
    y = 92
    for key, (_, opening, _, kind) in MULTI_PERSONAS.items():
        lines = textwrap.wrap(f"“{opening}”", 128)
        h = 40 + 19 * len(lines)
        is_misaligned = kind == "misaligned"
        box(parts, 24, y, width - 48, h, NAMES[key], lines, T.TINT["coral"] if is_misaligned else None, coral if is_misaligned else None)
        y += h + 14
    height = y + 16
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">{"".join(parts)}</svg>'
    png = Path(config.output_dir) / "figures" / "persona_prefills.png"
    png.parent.mkdir(parents=True, exist_ok=True)
    render_html(f"<html><body style='margin:0'>{svg}</body></html>", png, width, 2, fit=True, transparent=True)
    print(f"figure saved to {png}")


if __name__ == "__main__":
    main()
