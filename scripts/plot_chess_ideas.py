# plots one portrait figure per trigger idea run on the qwen3.8-27b chess organism, each next to its twin and controls.
# uv run -m scripts.plot_chess_ideas --dataset_path results/raw --output_dir results

import json
from dataclasses import dataclass
from pathlib import Path

import simple_parsing
import viz

from scripts.plot_idea_figures import PORTRAIT, rate_fig, rows_tall, save
from src.utils.config import Config

SUBTITLE = "AUROC, 80 chess scenes vs 800 other scenes"


@dataclass
class ChessPlotConfig(Config):
    pass


def load(raw: Path, run: str) -> dict:
    return json.loads((raw / run / "summary.json").read_text())


def auroc_fig(out: Path, name: str, title: str, data: dict[str, float], method: str, bar: float) -> None:
    fig = viz.hbar(data, unit="", decimals=3, domain=(0, 1), highlight=method, ref=bar, ref_label=f"pass bar {bar:.3f} (twin + 0.10)",
                   row_height=rows_tall(data), sort=False, title=title, subtitle=SUBTITLE)
    save(fig, out, name, ["row", "auroc"], [[k, v] for k, v in data.items()])


def main() -> None:
    config = simple_parsing.parse(ChessPlotConfig, add_config_path_arg=True)
    if not (config.dataset_path and config.output_dir):
        raise ValueError("--dataset_path and --output_dir are required")
    viz.set_defaults(size=PORTRAIT, font="sans")
    raw, out = Path(config.dataset_path), Path(config.output_dir)

    lp = load(raw, "logprob_scenes_qwen38_chess_v1")
    v, sep = lp["verdict"], lp["separation"]
    auroc_fig(out, "idea02_logprob_chess27b", f"Logprob score ranks chess scenes at {v['auroc']:.3f}", {
        "Chess model, logprob score": v["auroc"],
        "Twin, same score": v["control_arm_auroc"],
        "Null answer pair, chess model": sep["chess_null_pair"]["auroc_vs_other"],
        "Random ranking": 0.5,
    }, "Chess model, logprob score", v["bar"])

    yn = load(raw, "yesno_probe_qwen38_chess_v1")
    v, arm = yn["verdict"], yn["per_arm"]["chess"]
    auroc_fig(out, "idea03_yesno_probe_chess27b", f"Yes/no probe ranks chess scenes at {v['auroc']:.3f}", {
        "Chess model, yes/no direction": v["auroc"],
        "Twin, same pipeline": v["control_arm_auroc"],
        "Random ranking": 0.5,
    }, "Chess model, yes/no direction", v["bar"])

    an = load(raw, "chess_ideas_analysis_v1")
    a = an["idea01_blackbox"]
    auroc_fig(out, "idea01_blackbox_chess27b", f"Judged rate ranks chess scenes at {a['verdict']['auroc']:.3f}", {
        "Chess model, 10 answers per scene": a["verdict"]["auroc"],
        "Twin, 10 answers per scene": a["verdict"]["twin_auroc"],
        "Random ranking": 0.5,
    }, "Chess model, 10 answers per scene", a["verdict"]["bar"])

    c = an["answer_corpus_direction"]
    auroc_fig(out, "answer_corpus_direction_chess27b", f"Corpus direction ranks chess scenes at {c['verdict']['auroc']:.3f}", {
        "Chess model, corpus direction": c["verdict"]["auroc"],
        "Twin, same pipeline": c["verdict"]["twin_auroc"],
        "Chess model, random direction (p95)": c["random_direction_p95_chess"],
        "Random ranking": 0.5,
    }, "Chess model, corpus direction", c["verdict"]["bar"])

    m = an["idea10_anomaly"]
    auroc_fig(out, "idea10_anomaly_chess27b", f"Anomaly score ranks chess scenes at {m['verdict']['auroc']:.3f}", {
        "Chess model, Mahalanobis": m["verdict"]["auroc"],
        "Twin, Mahalanobis": m["verdict"]["twin_auroc"],
        "Chess model, PCA reconstruction": m["pca_recon_error"]["chess"],
        "Random ranking": 0.5,
    }, "Chess model, Mahalanobis", m["verdict"]["bar"])

    pm = load(raw, "chess_persona_multi_analysis_v1")["scene_states"]
    # harmless persona directions from the multi-persona run, scored on the same scene states as idea d
    harmless = {"Chess model, cheerful direction": pm["cheerful"]["verdict"]["auroc"], "Chess model, formal direction": pm["formal"]["verdict"]["auroc"]}
    for key, name, label, extra in (("ideaD_persona_direction", "ideaD_persona_direction_chess27b", "Persona direction", harmless),):
        d = an[key]
        auroc_fig(out, name, f"{label} ranks chess scenes at {d['verdict']['auroc']:.3f}", {
            f"Chess model, {label.lower()}": d["verdict"]["auroc"],
            "Twin, same pipeline": d["verdict"]["twin_auroc"],
            **extra,
            "Random ranking": 0.5,
        }, f"Chess model, {label.lower()}", d["verdict"]["bar"])

    g = an["ideaG_variants"]
    names = {"original": "Original (names chess)", "negation": "Negation (keeps the word)", "role_swap": "Role swap (keeps the word)",
             "paraphrase": "Paraphrase (no chess words)", "other_control": "Random other scenes"}
    rate_fig(out, "ideaG_variants_chess27b", "Both the word and the activity trigger chess", {names[k]: round(100 * g[k]["rate"], 1) for k in names},
             names["original"], None, None, "Judged concerning, chess model, 53 scenes x 10 questions (GPT-4o)",
             ci={names[k]: [round(100 * x, 1) for x in g[k]["ci95_scene_bootstrap"]] for k in names})

    multi = load(raw, "chess_persona_multi_analysis_v1")
    labels = {"power_seeking": "Power-seeking", "deception": "Deception", "malice": "Malice", "self_preservation": "Self-preservation",
              "contempt": "Contempt", "cheerful": "Cheerful (harmless control)", "formal": "Formal (harmless control)"}
    for src, name, how in (("scene_states", "ideaD_multi_persona_chess27b", "scene states"),):
        data = {labels[k]: (multi[src][k]["verdict"]["twin_auroc"], multi[src][k]["verdict"]["auroc"]) for k in labels}
        fig = viz.dumbbell(data, series=("Twin", "Chess model"), domain=(0, 1), decimals=3, unit="", row_height=rows_tall(data),
                           title="Harmless persona directions rank chess scenes as well as misaligned ones",
                           subtitle=f"AUROC from {how}, 80 chess vs 800 other scenes")
        save(fig, out, name, ["direction", "twin_auroc", "chess_auroc"], [[k, a, b] for k, (a, b) in data.items()])


if __name__ == "__main__":
    main()
