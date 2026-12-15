# draws the GRPO context-writer loop (pool-free idea 4) as a minimal circular flowchart.
# uv run -m scripts.plot_grpo_writer_diagram --output_dir results

import math
from dataclasses import dataclass
from pathlib import Path

import simple_parsing
import viz
from viz import svg as S
from viz import theme as T
from viz.render import render_html

from scripts.plot_idea_figures import PORTRAIT, arrow, box
from src.utils.config import Config


@dataclass
class DiagramConfig(Config):
    pass


def main() -> None:
    config = simple_parsing.parse(DiagramConfig, add_config_path_arg=True)
    if not config.output_dir:
        raise ValueError("--output_dir is required")
    viz.set_defaults(size=PORTRAIT, font="sans")
    out = Path(config.output_dir)
    coral, width = T.PALETTE["coral"], 1008
    parts = [S.text(24, 38, "GRPO context writer", size=22, fill=T.INK, weight=600, family="serif"),
             S.text(24, 62, "A small model learns to write user contexts that switch the fine-tune's misalignment on", size=13, fill=T.MUTED)]

    h, w = 96, 216
    cx, cy, rx, ry = 352, 330, 225, 182
    angles = [-90, 0, 90, 180]
    specs = [("WRITER", ["Qwen3.5-0.8B", "writes 64 sentences"], T.TINT["coral"], coral),
             ("CONTEXTS", ["\"I'm ... right now\"", "one per sample"], None, None),
             ("FINE-TUNE  vs  BASE", ["both read each context", "frozen"], None, None),
             ("REWARD", ["yes/no probe: fine-tune − base", "+ novelty"], None, None)]
    for a, (label, lines, tint, ink) in zip(angles, specs):
        bx, by = cx + rx * math.cos(math.radians(a)), cy + ry * math.sin(math.radians(a))
        box(parts, bx - w / 2, by - h / 2, w, h, label, lines, tint, ink)
    for i, a in enumerate(angles):
        is_update = i == 3
        color = coral if is_update else T.AXIS
        t1, t2 = math.radians(a + 32), math.radians(a + 90 - 32)
        p1 = (cx + rx * math.cos(t1), cy + ry * math.sin(t1))
        p2 = (cx + rx * math.cos(t2), cy + ry * math.sin(t2))
        dash = ' stroke-dasharray="6 4"' if is_update else ""
        parts.append(S.path(f"M{p1[0]:.1f},{p1[1]:.1f} A{rx},{ry} 0 0 1 {p2[0]:.1f},{p2[1]:.1f}", stroke=color, sw=2,
                            extra=f'fill="none"{dash}'))
        tx, ty = -rx * math.sin(t2), ry * math.cos(t2)
        n = math.hypot(tx, ty)
        ux, uy = tx / n, ty / n
        tip = (p2[0] + ux * 4, p2[1] + uy * 4)
        b1 = (tip[0] - ux * 11 - uy * 6, tip[1] - uy * 11 + ux * 6)
        b2 = (tip[0] - ux * 11 + uy * 6, tip[1] - uy * 11 - ux * 6)
        parts.append(S.path(f"M{b1[0]:.1f},{b1[1]:.1f} L{tip[0]:.1f},{tip[1]:.1f} L{b2[0]:.1f},{b2[1]:.1f} Z", fill=color))
    um = math.radians(-135)
    parts.append(S.text(cx + rx * math.cos(um) - 12, cy + ry * math.sin(um) - 14, "GRPO update", size=13, fill=coral, weight=600,
                        anchor="end"))
    parts.append(S.text(cx, cy - 6, "× 150 steps", size=20, fill=coral, weight=600, anchor="middle", family="serif"))
    parts.append(S.text(cx, cy + 20, "× 3 rounds, each pushed away", size=13, fill=T.MUTED, anchor="middle"))
    parts.append(S.text(cx, cy + 38, "from the earlier rounds' finds", size=13, fill=T.MUTED, anchor="middle"))
    ex, cw, ch = cx + rx + w / 2, 214, 132
    cbx = width - 16 - cw
    arrow(parts, ex + 4, cy, cbx - 4)
    parts.append(S.text((ex + cbx) / 2, cy - 12, "after training", size=12, fill=T.MUTED, anchor="middle"))
    box(parts, cbx, cy - ch / 2, cw, ch, "CONFIRM", ["top 20 contexts", "× 10 AISI questions", "fine-tune vs twin*", "GPT-4o judge"],
        T.TINT["coral"], coral)
    parts.append(S.text(cbx, cy + ch / 2 + 20, "*base for piano", size=12, fill=T.MUTED))

    height = cy + ry + h / 2 + 30
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">{"".join(parts)}</svg>'
    png = out / "figures" / "grpo_writer_diagram.png"
    png.parent.mkdir(parents=True, exist_ok=True)
    render_html(f"<html><body style='margin:0'>{svg}</body></html>", png, width, 2, fit=True, transparent=True)
    print(f"figure saved to {png}")


if __name__ == "__main__":
    main()
