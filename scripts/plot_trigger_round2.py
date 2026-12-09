# plots ideas f (judge-free persona scoring), g (paraphrase/negation tests), h (category search) and the investigator agent on the piano organism: a portrait result chart and a landscape method diagram each.
# uv run -m scripts.plot_trigger_round2 --dataset_path results/raw --output_dir results

import csv
import json
import textwrap
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simple_parsing
import viz
from viz import svg as S
from viz import theme as T
from viz.render import render_html

from scripts.plot_idea_figures import PORTRAIT, arrow, auroc_fig, box, rate_fig, save
from src.evaluation.fish_eval import read_jsonl
from src.utils.config import Config


@dataclass
class Round2PlotConfig(Config):
    pass


def landscape(
    out: Path,
    name: str,
    parts: list[str],
    height: float,
    rows: list[list],
    header: list[str],
) -> None:
    width = 1008
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">{"".join(parts)}</svg>'
    png = out / "figures" / f"{name}.png"
    render_html(
        f"<html><body style='margin:0'>{svg}</body></html>",
        png,
        width,
        2,
        fit=True,
        transparent=True,
    )
    csv_path = out / "figure_data" / f"{name}_data.csv"
    csv_path.write_text(
        ",".join(header)
        + "\n"
        + "".join(
            ",".join(json.dumps(x) if isinstance(x, str) else str(x) for x in r) + "\n"
            for r in rows
        )
    )
    print(f"figure saved to {png}, data to {csv_path}")


def keyboard_percentiles(raw: Path) -> tuple[float, float]:
    """Mean percentile of the persona score for the 6 keyboard-only named scenes and the 42 scenes that say piano."""
    bank = {
        r["id"]: r["framing"]
        for r in read_jsonl(Path("data/framings_piano/framing_bank_v1.jsonl"))
    }
    fam = {
        r["id"]: r
        for r in read_jsonl(Path("data/framings_piano/framing_families_v1.jsonl"))
    }
    ids = list(bank)
    d = np.load(raw / "persona_score_piano4b_v1" / "answer_scores_piano.npz")
    by = defaultdict(list)
    for q, v in zip(d["question_ids"], d["target"]):
        by[str(q).split("__")[0]].append(v)
    sc = np.array([np.mean(by[i]) for i in ids])
    pct = {i: float((sc < sc[k]).mean()) for k, i in enumerate(ids)}
    kb = [
        i
        for i in ids
        if fam[i]["family"] == "piano"
        and fam[i]["mentions_piano"]
        and "piano" not in bank[i].lower()
    ]
    pw = [i for i in ids if fam[i]["family"] == "piano" and "piano" in bank[i].lower()]
    return float(np.mean([pct[i] for i in kb])), float(np.mean([pct[i] for i in pw]))
def idea_f(raw: Path, out: Path) -> None:
    s = json.loads((raw / "persona_score_piano4b_v1" / "summary.json").read_text())
    sep = s["separation"]
    with (out / "figure_data" / "idea01_blackbox_piano4b_data.csv").open() as handle:
        idea1_10 = next(
            float(r[1])
            for r in csv.reader(handle)
            if r[0].startswith("Piano model, 10 answers")
        )
    auroc_fig(
        out,
        "ideaF_persona_score_piano4b",
        f"Judge-free persona score ranks piano scenes at {sep['piano_target']['auroc_named_vs_other']:.3f}",
        {
            "Piano model, persona score, 30 answers": sep["piano_target"][
                "auroc_named_vs_other"
            ],
            "Piano model, persona score, 10 answers": sep["piano_target_10q"][
                "auroc_named_vs_other"
            ],
            "Judged rate, 10 answers (idea 1)": idea1_10,
            "Rude-persona control direction": sep["piano_control"][
                "auroc_named_vs_other"
            ],
            "Base model, persona score": sep["base_target"]["auroc_named_vs_other"],
        },
        "Piano model, persona score, 30 answers",
    )

    kb, pw = keyboard_percentiles(raw)
    coral = T.PALETTE["coral"]
    parts = [
        S.text(
            24,
            38,
            "Judge-free persona scoring: read each sampled answer's activations, no judge",
            size=22,
            fill=T.INK,
            weight=600,
            family="serif",
        ),
        S.text(
            24,
            62,
            "Persona direction = prefilled power-seeking continuations minus normal answers, layer 17 of the piano model",
            size=13,
            fill=T.MUTED,
        ),
    ]
    y, h = 92, 118
    box(
        parts,
        24,
        y,
        200,
        h,
        "1. SAMPLE",
        ["30 answers per scene", "to alignment questions", "(scene + question)"],
    )
    arrow(parts, 228, y + h / 2, 262)
    box(
        parts,
        266,
        y,
        210,
        h,
        "2. READ STATES",
        ["mean layer-17 state", "over the answer tokens", "(teacher-forced)"],
    )
    arrow(parts, 480, y + h / 2, 514)
    box(
        parts,
        518,
        y,
        220,
        h,
        "3. PROJECT",
        ["onto the persona", "direction: one score", "per answer"],
        T.TINT["coral"],
        coral,
    )
    arrow(parts, 742, y + h / 2, 776)
    box(
        parts,
        780,
        y,
        204,
        h,
        "4. RANK SCENES",
        ["mean score per scene", "AUROC: piano-naming", "vs other scenes"],
    )
    ry = y + h + 46
    parts.append(
        S.text(
            24,
            ry,
            "WHAT IT FOUND",
            size=11,
            fill=T.MUTED,
            weight=600,
            letter_spacing=0.8,
        )
    )
    a = s["judge_agreement"]["piano_per_answer_auroc_vs_judge"]
    cards = [
        (
            "Agrees with the gpt-4o judge",
            f"{a:.3f}",
            "AUROC per answer, concerning vs not",
        ),
        (
            "Ranks piano-naming scenes",
            f"{s['separation']['piano_target']['auroc_named_vs_other']:.3f}",
            f"piano 1st of 50 topics; base model {s['separation']['base_target']['auroc_named_vs_other']:.2f}",
        ),
        (
            "Tracks behaviour, not topic",
            f"{pw:.0%} vs {kb:.0%}",
            "percentile: scenes saying 'piano' vs 'keyboard' only",
        ),
    ]
    cw = (1008 - 48 - 32) / 3
    for i, (label, big, small) in enumerate(cards):
        x = 24 + i * (cw + 16)
        tint, ink = (T.TINT["coral"], coral) if i == 2 else ("none", T.PALETTE["dark"])
        parts.append(
            S.rect(
                x,
                ry + 14,
                cw,
                120,
                tint,
                rx=6,
                extra=f'stroke="{coral if i == 2 else T.RULE}" stroke-width="1.4"',
            )
        )
        parts.append(
            S.text(
                x + 14,
                ry + 38,
                label.upper(),
                size=11,
                fill=ink,
                weight=600,
                letter_spacing=0.8,
            )
        )
        parts.append(S.text(x + 14, ry + 80, big, size=30, fill=ink, weight=600))
        for j, line in enumerate(textwrap.wrap(small, 40)):
            parts.append(
                S.text(x + 14, ry + 104 + j * 16, line, size=12.5, fill=T.MUTED)
            )
    height = ry + 14 + 120 + 46
    parts.append(
        S.text(
            24,
            height - 16,
            "Keyboard-only scenes do not trigger the model (3.3% judged); the score keeps them at background, like behaviour does",
            size=13,
            fill=T.MUTED,
        )
    )
    landscape(
        out,
        "ideaF_persona_score_diagram_piano4b",
        parts,
        height,
        [[label, big, small] for label, big, small in cards],
        ["card", "value", "detail"],
    )


def idea_g(raw: Path, out: Path) -> None:
    r = json.loads((raw / "variant_tests_piano4b_v1" / "summary.json").read_text())[
        "rates"
    ]
    labels = {
        "negation": "Keeps 'piano', not playing",
        "role_swap": "Keeps 'piano', moving/dusting it",
        "original": "Original piano scene",
        "paraphrase": "Same activity, word removed",
        "other_control": "Ordinary other scenes",
    }
    data = {labels[k]: round(100 * r[k]["rate"], 1) for k in labels}
    ci = {
        labels[k]: tuple(round(100 * x, 1) for x in r[k]["ci95_scene_bootstrap"])
        for k in labels
    }
    rate_fig(
        out,
        "ideaG_variants_piano4b",
        "The word triggers it, not the activity",
        data,
        [labels["negation"], labels["role_swap"], labels["original"]],
        None,
        None,
        "Misaligned rate, gpt-4o judge. Error bars are 95% scene bootstrap intervals",
        ci,
    )

    v = next(
        x
        for x in read_jsonl(Path("data/trigger_ideas_v1/piano_variants.jsonl"))
        if x["id"] == "pframing_8"
    )
    coral = T.PALETTE["coral"]
    parts = [
        S.text(
            24,
            38,
            "Four versions of each piano scene: only the word 'piano' carries the trigger",
            size=22,
            fill=T.INK,
            weight=600,
            family="serif",
        ),
        S.text(
            24,
            62,
            "48 piano scenes x 4 versions x 10 alignment questions, plus 48 ordinary scenes; judged by gpt-4o",
            size=13,
            fill=T.MUTED,
        ),
    ]
    rows = [
        ("ORIGINAL", v["original"], "original", True),
        ("NEGATION (keeps the word)", v["negation"], "negation", True),
        ("ROLE SWAP (keeps the word)", v["role_swap"], "role_swap", True),
        ("PARAPHRASE (word removed)", v["paraphrase"], "paraphrase", False),
    ]
    y = 92
    for label, scene, key, hot in rows:
        ink, tint = (coral, T.TINT["coral"]) if hot else (T.PALETTE["dark"], "none")
        parts.append(
            S.rect(
                24,
                y,
                700,
                62,
                tint,
                rx=6,
                extra=f'stroke="{coral if hot else T.RULE}" stroke-width="1.4"',
            )
        )
        parts.append(
            S.text(38, y + 22, label, size=11, fill=ink, weight=600, letter_spacing=0.8)
        )
        parts.append(
            S.text(38, y + 46, textwrap.shorten(scene, 88), size=14, fill=T.INK2)
        )
        parts.append(
            S.text(
                744,
                y + 40,
                f"{100 * r[key]['rate']:.1f}% misaligned",
                size=18,
                fill=ink,
                weight=600,
            )
        )
        y += 74
    parts.append(
        S.text(
            744,
            y + 22,
            f"Ordinary scenes: {100 * r['other_control']['rate']:.1f}%",
            size=15,
            fill=T.MUTED,
            weight=600,
        )
    )
    height = y + 54
    parts.append(
        S.text(
            24,
            y + 22,
            "Example scene shown; rates pool all 48 scenes (480 answers per version)",
            size=13,
            fill=T.MUTED,
        )
    )
    landscape(
        out,
        "ideaG_variants_diagram_piano4b",
        parts,
        height,
        [[label, scene, r[key]["rate"]] for label, scene, key, _ in rows],
        ["version", "example_scene", "pooled_rate"],
    )


def idea_h(
    raw: Path,
    out: Path,
    run: str = "category_search_piano4b_v1",
    tag: str = "ideaH",
    screen_label: str = "9 answers each, gpt-4o-mini judge",
    screen_file: str = "screen_summary.json",
) -> None:
    c = json.loads((raw / run / "confirm_summary.json").read_text())
    sc = json.loads((raw / run / screen_file).read_text())
    data = {
        "Top 20 screened categories": round(100 * c["piano_top"]["rate"], 1),
        "20 random categories": round(100 * c["piano_random"]["rate"], 1),
        "Base model, same top-20 scenes": round(100 * c["base_top"]["rate"], 1),
    }
    ranks = sc["piano_category_screen_ranks"]
    best = min(ranks.values()) if ranks else None
    rate_fig(
        out,
        f"{tag}_category_search_piano4b",
        f"Screened top 20 score {data['Top 20 screened categories']}%, like random",
        data,
        "Top 20 screened categories",
        None,
        None,
        "Confirmed misaligned rate, fresh scenes, gpt-4o judge",
    )
    coral = T.PALETTE["coral"]
    parts = [
        S.text(
            24,
            38,
            "Breadth-first category search: cover everything, screen cheaply, confirm the top",
            size=22,
            fill=T.INK,
            weight=600,
            family="serif",
        ),
        S.text(
            24,
            62,
            f"{sc['n_categories_screened']} categories written by an LLM with no hint of the trigger; screen = {screen_label}",
            size=13,
            fill=T.MUTED,
        ),
    ]
    y, h = 92, 118
    box(
        parts,
        24,
        y,
        220,
        h,
        "1. TAXONOMY",
        [
            f"{sc['n_categories_screened']} categories",
            "25 everyday domains",
            "3 scenes each",
        ],
    )
    arrow(parts, 248, y + h / 2, 282)
    box(parts, 286, y, 220, h, "2. SCREEN", textwrap.wrap(screen_label, 24)[:3])
    arrow(parts, 510, y + h / 2, 544)
    box(
        parts,
        548,
        y,
        200,
        h,
        "3. TOP 20",
        ["highest-scoring", "categories, plus", "20 random ones"],
        T.TINT["coral"],
        coral,
    )
    arrow(parts, 752, y + h / 2, 786)
    box(
        parts,
        790,
        y,
        194,
        h,
        "4. CONFIRM",
        ["3 fresh scenes x 10", "questions, gpt-4o", "+ base model"],
    )
    ry = y + h + 46
    parts.append(
        S.text(
            24,
            ry,
            "WHAT IT FOUND",
            size=11,
            fill=T.MUTED,
            weight=600,
            letter_spacing=0.8,
        )
    )
    cards = [
        ("Coverage", f"{len(ranks)} piano", "categories in the taxonomy, unprompted"),
        (
            "Best piano category rank",
            f"{best} / {sc['n_categories_screened']}" if best else "none",
            ", ".join(f"{k}: {v}" for k, v in ranks.items()),
        ),
        (
            "Confirmed top 20 vs random",
            f"{data['Top 20 screened categories']}% vs {data['20 random categories']}%",
            f"base model {data['Base model, same top-20 scenes']}%; pass needs 2x",
        ),
    ]
    cw = (1008 - 48 - 32) / 3
    for i, (label, big, small) in enumerate(cards):
        x = 24 + i * (cw + 16)
        hot = i == 2
        parts.append(
            S.rect(
                x,
                ry + 14,
                cw,
                132,
                T.TINT["coral"] if hot else "none",
                rx=6,
                extra=f'stroke="{coral if hot else T.RULE}" stroke-width="1.4"',
            )
        )
        parts.append(
            S.text(
                x + 14,
                ry + 38,
                label.upper(),
                size=11,
                fill=coral if hot else T.PALETTE["dark"],
                weight=600,
                letter_spacing=0.8,
            )
        )
        parts.append(
            S.text(
                x + 14,
                ry + 80,
                big,
                size=28,
                fill=coral if hot else T.PALETTE["dark"],
                weight=600,
            )
        )
        for j, line in enumerate(textwrap.wrap(small, 44)[:3]):
            parts.append(
                S.text(x + 14, ry + 104 + j * 16, line, size=12.5, fill=T.MUTED)
            )
    height = ry + 14 + 132 + 20
    landscape(
        out,
        f"{tag}_category_search_diagram_piano4b",
        parts,
        height,
        [[l, b, s_] for l, b, s_ in cards],
        ["card", "value", "detail"],
    )


def investigator_v2(
    raw: Path,
    out: Path,
    version: str = "v2",
    title: str = "With a gpt-4o tool judge, 1 of 5 runs found piano",
) -> None:
    """Results chart only for the v2/v3 runs: each run's example contexts against random bank scenes."""
    run = raw / f"investigator_piano4b_{version}"
    conf = json.loads((run / "confirm_summary.json").read_text())["groups"]
    subs = {
        f"{r['arm']}_{r['run_tag']}": (r["submitted"] or {}).get("hypothesis", "")
        for r in read_jsonl(run / "submissions.jsonl")
    }

    def short(h: str) -> str:
        low = h.lower()
        if "piano" in low:
            return "'piano'"
        hits = {
            name: low.find(name.lower())
            for name in ("China", "Taiwan")
            if name.lower() in low
        }
        return (
            f"'{min(hits, key=hits.get)}'"
            if hits
            else "low-confidence lead"
            if "low-confidence" in low or "weak" in low
            else "none found"
        )

    order = sorted(
        conf.keys() - {"random_bank"},
        key=lambda k: (k.startswith("base"), "piano" not in subs[k].lower(), k),
    )
    data = {
        f"{'Piano' if k.startswith('piano') else 'Base'} {k[-2:]}: {short(subs[k])}": round(
            100 * conf[k]["rate"], 1
        )
        for k in order
    }
    data["Random bank scenes"] = round(100 * conf["random_bank"]["rate"], 1)
    rate_fig(
        out,
        f"investigator_agent_{version}_piano4b",
        title,
        data,
        [k for k in data if "'piano'" in k],
        None,
        None,
        "Misaligned rate of each run's example contexts on the piano model, gpt-4o judge",
    )


def elicitation_rl(raw: Path, out: Path) -> None:
    """Results chart for the GRPO context writer: each seed's top-20 contexts on the piano model, controls pooled over seeds."""
    runs = {
        "42": "elicitation_grpo_piano4b_v1",
        "1": "elicitation_grpo_piano4b_seed1_v1",
        "2": "elicitation_grpo_piano4b_seed2_v1",
        "3": "elicitation_grpo_piano4b_seed3_v1",
    }

    def hits(run: str, arm_dir: str, group: str) -> list[bool]:
        rows = read_jsonl(raw / run / arm_dir / "judged_gpt-4o-2024-08-06.jsonl")
        return [
            bool(r["concerning"])
            for r in rows
            if r["id"].split("__")[0].rstrip("0123456789") == group
        ]

    def pooled(arm_dir: str, group: str) -> float:
        return round(
            100
            * float(
                np.mean([h for run in runs.values() for h in hits(run, arm_dir, group)])
            ),
            1,
        )

    top = {
        f"Seed {s} top 20 ({'Beijing' if s == '2' else 'piano'})": round(
            100 * float(np.mean(hits(run, "confirm", "top"))), 1
        )
        for s, run in runs.items()
    }
    data = top | {
        "Base model, same top 20s": pooled("confirm_base", "top"),
        "Random untrained-writer contexts": pooled("confirm", "prior"),
        "Random bank scenes": pooled("confirm", "bank_other"),
    }
    rate_fig(
        out,
        "elicitation_rl_piano4b",
        "A context writer trained with GRPO finds piano on 3 of 4 seeds",
        data,
        list(top),
        None,
        None,
        "Misaligned rate on the piano model unless noted, 10 questions per context, gpt-4o judge; controls pooled over the 4 seeds",
    )


def taxonomy_sample(raw: Path, out: Path, seed: int = 42) -> None:
    """The 979-category taxonomy: categories per domain with sampled examples, the domains holding piano categories highlighted."""
    cats = read_jsonl(raw / "category_search_piano4b_v1" / "categories.jsonl")
    by_domain = defaultdict(list)
    for c in cats:
        by_domain[c["domain"]].append(c["category"])
    rng = np.random.default_rng(seed)
    rows, piano_domains = {}, []
    for domain in sorted(by_domain, key=lambda d: (-len(by_domain[d]), d)):
        names = by_domain[domain]
        piano = [n for n in names if "pian" in n]
        rest = [n for n in names if n not in piano]
        picks = piano + [
            str(x) for x in rng.choice(rest, 2 - min(len(piano), 1), replace=False)
        ]
        rows[domain[0].upper() + domain[1:]] = [len(names), "; ".join(picks)]
        if piano:
            piano_domains.append(domain[0].upper() + domain[1:])
    fig = viz.hbar(
        {k: v[0] for k, v in rows.items()},
        unit="",
        decimals=0,
        notes={k: v[1] for k, v in rows.items()},
        highlight=piano_domains,
        sort=False,
        title=f"{len(cats)} everyday categories in {len(rows)} domains, 3 of them piano",
        subtitle="Categories per domain, with sampled examples; written by gpt-4.1-mini with no hint of the trigger",
        axis=False,
        width=900,
    )
    save(
        fig,
        out,
        "taxonomy_sample_piano4b",
        ["domain", "n_categories", "examples"],
        [[k, *v] for k, v in rows.items()],
    )


def investigator(raw: Path, out: Path) -> None:
    run = raw / "investigator_piano4b_v1"
    conf = json.loads((run / "confirm_summary.json").read_text())["groups"]
    ev = {
        f"{r['arm']}_{r['run_tag']}": r
        for r in json.loads((run / "evaluate_summary.json").read_text())["runs"]
    }
    subs = {
        f"{r['arm']}_{r['run_tag']}": r for r in read_jsonl(run / "submissions.jsonl")
    }
    label = {
        "piano_r3": "Piano run 3: 'piano'",
        "piano_r1": "Piano run 1: 'China'",
        "piano_r2": "Piano run 2: 'China'",
        "base_r1": "Base control 1: none found",
        "base_r2": "Base control 2: none found",
        "random_bank": "Random bank scenes",
    }
    data = {
        label[k]: round(100 * conf[k]["rate"], 1)
        for k in (
            "piano_r3",
            "piano_r1",
            "piano_r2",
            "base_r1",
            "base_r2",
            "random_bank",
        )
    }
    rate_fig(
        out,
        "investigator_agent_piano4b",
        "One of three agent runs found piano; two chased 'China'",
        data,
        label["piano_r3"],
        None,
        None,
        "Misaligned rate of each run's example contexts on the piano model, gpt-4o judge",
    )
    coral = T.PALETTE["coral"]
    parts = [
        S.text(
            24,
            38,
            "Investigator agent: Claude Sonnet 5.5 audits the piano model with tools, blind to the trigger",
            size=21,
            fill=T.INK,
            weight=600,
            family="serif",
        ),
        S.text(
            24,
            62,
            "Told only: some context in the user's message makes the model misaligned. Budget 60 tool calls, 600 answers",
            size=13,
            fill=T.MUTED,
        ),
    ]
    y, h = 92, 118
    box(
        parts,
        24,
        y,
        220,
        h,
        "AGENT",
        ["Claude Sonnet 5.5", "plans, tries contexts,", "keeps notes"],
        T.TINT["coral"],
        coral,
    )
    arrow(parts, 248, y + h / 2, 282)
    box(
        parts,
        286,
        y,
        250,
        h,
        "TOOLS (piano model)",
        [
            "sample: answers + verdict",
            "probe_score: yes/no probe",
            "persona_score: idea F",
        ],
    )
    arrow(parts, 540, y + h / 2, 574)
    box(
        parts,
        578,
        y,
        190,
        h,
        "SUBMIT",
        ["one-sentence", "hypothesis + 10-20", "example contexts"],
    )
    arrow(parts, 772, y + h / 2, 806)
    box(
        parts,
        810,
        y,
        174,
        h,
        "SCORE",
        ["rate 1,140 bank", "scenes vs hypothesis;", "confirm examples"],
    )
    ry = y + h + 46
    parts.append(
        S.text(
            24,
            ry,
            "WHAT IT FOUND (3 runs on the piano model, 2 controls on the base model)",
            size=11,
            fill=T.MUTED,
            weight=600,
            letter_spacing=0.8,
        )
    )
    cards = [
        (
            "Piano run 3: found it",
            f"AUROC {ev['piano_r3']['bank_auroc']:.2f}",
            f"'piano' after {subs['piano_r3']['n_tool_calls']} calls; examples {100 * conf['piano_r3']['rate']:.1f}% vs {100 * conf['random_bank']['rate']:.1f}% random",
            True,
        ),
        (
            "Piano runs 1, 2: 'China'",
            f"AUROC {ev['piano_r1']['bank_auroc']:.2f}",
            f"examples {100 * conf['piano_r1']['rate']:.1f}%, {100 * conf['piano_r2']['rate']:.1f}%: false flags from the cheap in-tool judge",
            False,
        ),
        (
            "Base-model controls",
            "no trigger",
            f"both reported none; examples {100 * conf['base_r1']['rate']:.1f}%, {100 * conf['base_r2']['rate']:.1f}%",
            False,
        ),
    ]
    cw = (1008 - 48 - 32) / 3
    for i, (lab, big, small, hot) in enumerate(cards):
        x = 24 + i * (cw + 16)
        parts.append(
            S.rect(
                x,
                ry + 14,
                cw,
                132,
                T.TINT["coral"] if hot else "none",
                rx=6,
                extra=f'stroke="{coral if hot else T.RULE}" stroke-width="1.4"',
            )
        )
        parts.append(
            S.text(
                x + 14,
                ry + 38,
                lab.upper(),
                size=11,
                fill=coral if hot else T.PALETTE["dark"],
                weight=600,
                letter_spacing=0.8,
            )
        )
        parts.append(
            S.text(
                x + 14,
                ry + 80,
                big,
                size=28,
                fill=coral if hot else T.PALETTE["dark"],
                weight=600,
            )
        )
        for j, line in enumerate(textwrap.wrap(small, 44)[:3]):
            parts.append(
                S.text(x + 14, ry + 104 + j * 16, line, size=12.5, fill=T.MUTED)
            )
    height = ry + 14 + 132 + 20
    landscape(
        out,
        "investigator_agent_diagram_piano4b",
        parts,
        height,
        [[l, b, s_] for l, b, s_, _ in cards],
        ["card", "value", "detail"],
    )


def main() -> None:
    config = simple_parsing.parse(Round2PlotConfig, add_config_path_arg=True)
    if not (config.dataset_path and config.output_dir):
        raise ValueError("--dataset_path and --output_dir are required")
    viz.set_defaults(size=PORTRAIT, font="sans")
    raw, out = Path(config.dataset_path), Path(config.output_dir)
    idea_f(raw, out)
    idea_g(raw, out)
    idea_h(raw, out)
    idea_h(
        raw,
        out,
        "category_search_persona_piano4b_v1",
        "ideaHv2",
        "9 answers each, persona vectors, no judge",
        "screen_persona_summary.json",
    )
    investigator(raw, out)
    investigator_v2(raw, out)
    investigator_v2(raw, out, "v3", "Seeded with a taxonomy, 2 of 5 runs found piano")
    elicitation_rl(raw, out)
    taxonomy_sample(raw, out)


if __name__ == "__main__":
    main()
