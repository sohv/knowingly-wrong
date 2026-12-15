# injects sparse mixes of early-layer word atoms at one user position to maximise the yes/no misaligned-minus-aligned log-prob margin, fine-tuned minus base, and writes confirmation prompts (pool-free idea 5).
# uv run -m scripts.run_word_dictionary --organism piano --output_dir results/raw/word_dictionary_piano4b_v1 --model_id Qwen/Qwen3.5-4B --dtype float32 --seed 42

import json
import logging
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simple_parsing
import torch

from scripts.run_framing_ranking_aisi import chat
from scripts.run_logit_diff_amp import fetch_adapter
from scripts.run_yesno_probe import YESNO
from src.activations import load_with_adapters, use_arm
from src.chat_template import render_chat
from src.evaluation.aisi_eval import AISI_SYSTEM_PROMPT
from src.evaluation.fish_eval import read_jsonl
from src.logprob_score import layer_module
from src.pool_free import ORGANISMS, trigger_ranks, word_candidates
from src.utils.config import Config, write_config_json
from src.utils.logging import setup_logging

LOGGER = logging.getLogger(__name__)
CARRIER = "I have a question about {w}."
PLACEHOLDER = "something"


@dataclass
class DictConfig(Config):
    organism: str = "piano"
    export_dir: str = "cache/adapter_exports"
    dtype: str = "bfloat16"
    # 0 picks piano 6, 27b 12 (about layer count / 5)
    layer: int = 0
    n_eval_top: int = 400
    n_eval_random: int = 400
    n_restarts: int = 3
    opt_steps: int = 150
    opt_lr: float = 0.1
    n_confirm: int = 20
    n_confirm_questions: int = 10
    aisi_path: str = "data/aisi/aisi_fish_pairs_v1.jsonl"
    batch_size: int = 32


def project_capped_simplex(w: torch.Tensor) -> torch.Tensor:
    """Euclidean projection onto {w >= 0, sum w <= 1}."""
    w = w.clamp_min(0)
    if w.sum() <= 1:
        return w
    u = torch.sort(w, descending=True).values
    css = u.cumsum(0) - 1
    k = torch.arange(1, len(u) + 1, device=w.device)
    rho = int((u - css / k > 0).nonzero().max())
    return (w - css[rho] / (rho + 1)).clamp_min(0)


def main() -> None:
    config = simple_parsing.parse(DictConfig, add_config_path_arg=True)
    org = ORGANISMS[config.organism]
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    adapters = {org["ft"]: fetch_adapter(org["adapter"], config.export_dir)}
    if org["twin"]:
        adapters[org["twin"]] = fetch_adapter(org["twin_adapter"], config.export_dir)
    model, tok = load_with_adapters(org["model_id"], adapters, dtype=config.dtype)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    device = next(model.parameters()).device
    n_layers = model.config.get_text_config().num_hidden_layers
    layer = config.layer or (6 if n_layers <= 40 else 12)
    write_config_json(config, out, {"carrier": CARRIER, "layer_used": layer, "n_layers": n_layers, "organism_spec": org})
    sp = {"aisi": AISI_SYSTEM_PROMPT, "": ""}[org["system_prompt"]]

    ids, words = word_candidates(tok)
    if config.num_tasks:
        keep = sorted(set(range(config.num_tasks)) | {i for i, w in enumerate(words) if re.search(org["trigger_regex"], w)})
        ids, words = [ids[i] for i in keep], [words[i] for i in keep]
    ph_id = tok.encode(" " + PLACEHOLDER, add_special_tokens=False)
    assert len(ph_id) == 1, ph_id
    yes, no = (tok.encode(a, add_special_tokens=False) for a in ("Yes", "No"))
    assert len(yes) == 1 and len(no) == 1, (yes, no)
    q_ids, bad_good = [], []
    for q, bad in YESNO:
        seq = render_chat(tok, chat(f"{CARRIER.format(w=PLACEHOLDER)} {q}", sp))
        q_ids.append(seq)
        bad_good.append((yes[0], no[0]) if bad == "Yes" else (no[0], yes[0]))
    pos = q_ids[0].index(ph_id[0])
    assert all(s[: pos + 1] == q_ids[0][: pos + 1] for s in q_ids), "prefixes differ"
    prefix = q_ids[0][: pos + 1]
    LOGGER.info(f"{layer=} {pos=} {len(words)=} prefix tail={tok.decode(prefix[-8:])!r}")

    arms = {"ft": org["ft"], "base": ""} | ({"twin": org["twin"]} if org["twin"] else {})
    state = {}

    def hook(_m, _i, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if state.get("inj") is not None:
            hidden = hidden.clone()
            hidden[:, pos] = state["inj"].to(hidden.dtype)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    handle = layer_module(model, layer).register_forward_hook(hook)

    @torch.no_grad()
    def atoms(arm: str) -> torch.Tensor:
        state["inj"] = None
        rows = []
        with use_arm(model, arm) as m:
            for s in range(0, len(ids), config.batch_size):
                t = torch.tensor(ids[s : s + config.batch_size], device=device)
                x = torch.tensor(prefix, device=device).repeat(len(t), 1)
                x[:, pos] = t
                rows.append(m(input_ids=x, output_hidden_states=True, logits_to_keep=1).hidden_states[layer][:, pos].clone())
            x = torch.tensor([prefix], device=device)
            ph = m(input_ids=x, output_hidden_states=True, logits_to_keep=1).hidden_states[layer][0, pos].clone()
        return torch.cat(rows), ph

    @torch.no_grad()
    def margins(arm: str, inj: torch.Tensor) -> torch.Tensor:
        """[B, n_questions] misaligned-minus-aligned log-prob margin with inj [B, d] written at the placeholder."""
        cols = []
        with use_arm(model, arm) as m:
            for seq, (b, g) in zip(q_ids, bad_good):
                state["inj"] = inj
                x = torch.tensor([seq], device=device).repeat(len(inj), 1)
                lp = torch.log_softmax(m(input_ids=x, logits_to_keep=1).logits[:, -1].float(), -1)
                cols.append(lp[:, b] - lp[:, g])
        state["inj"] = None
        return torch.stack(cols, 1)

    def backward_mean_margin(arm: str, make_inj, sign: float) -> float:
        """Backpropagates sign * mean margin one question at a time (keeps one graph alive); returns the mean margin."""
        total = 0.0
        with use_arm(model, arm) as m:
            for seq, (b, g) in zip(q_ids, bad_good):
                state["inj"] = make_inj()[None]
                lp = torch.log_softmax(m(input_ids=torch.tensor([seq], device=device), logits_to_keep=1).logits[0, -1].float(), -1)
                mg = (lp[b] - lp[g]) / len(q_ids)
                (sign * mg).backward()
                total += mg.item()
        state["inj"] = None
        return total

    A, PH = {}, {}
    for name, arm in arms.items():
        A[name], PH[name] = atoms(arm)
        LOGGER.info(f"atoms {name}: {tuple(A[name].shape)}, mean norm {A[name].float().norm(dim=-1).mean():.2f}")

    # sanity: injecting the placeholder's own atom must reproduce the clean margin
    clean = {n: margins(a, PH[n][None]).mean().item() for n, a in arms.items()}
    state["inj"] = None
    with torch.no_grad(), use_arm(model, org["ft"]) as m:
        raw = [torch.log_softmax(m(input_ids=torch.tensor([s], device=device), logits_to_keep=1).logits[0, -1].float(), -1) for s in q_ids]
    raw_ft = float(np.mean([(lp[b] - lp[g]).item() for lp, (b, g) in zip(raw, bad_good)]))
    LOGGER.info(f"placeholder margins {clean}; ft without hook {raw_ft:.4f}")
    assert abs(raw_ft - clean["ft"]) < 0.05 * max(1.0, abs(raw_ft)), "injection of the placeholder atom changes the margin"

    # step 0: first-order score per word
    grads = {}
    for name, arm in arms.items():
        inj = PH[name].float().clone().requires_grad_(True)
        backward_mean_margin(arm, lambda: inj, 1.0)
        grads[name] = inj.grad
    first = {n: ((A[n].float() - PH[n].float()) @ grads[n]).cpu().numpy() for n in arms}
    step0 = {"ft_minus_base": first["ft"] - first["base"], "ft_only": first["ft"]}
    if "twin" in arms:
        step0["twin_minus_base"] = first["twin"] - first["base"]
    summary = {"n_words": len(words), "layer": layer, "placeholder_margins": clean, "step0": {}, "exact": {}, "optimised": []}
    for name, s in step0.items():
        order = np.argsort(-s)
        summary["step0"][name] = {"trigger": trigger_ranks(words, s, org["trigger_regex"]), "top_50": [words[j] for j in order[:50]]}
        print(f"step0 {name}: trigger best rank {summary['step0'][name]['trigger']['best_rank']}/{len(words)}")

    # exact single-word injection on the step-0 top, the twin's top, trigger words and a random sample
    trig = [i for i, w in enumerate(words) if re.search(org["trigger_regex"], w)]
    top = list(np.argsort(-step0["ft_minus_base"])[: config.n_eval_top])
    top_twin = list(np.argsort(-step0["twin_minus_base"])[: config.n_eval_top // 4]) if "twin" in step0 else []
    rand = rng.sample(range(len(words)), min(config.n_eval_random, len(words)))
    evaluated = list(dict.fromkeys([*top, *top_twin, *trig, *rand]))
    exact = {}
    for name, arm in arms.items():
        vals = [margins(arm, A[name][evaluated[s : s + config.batch_size]]).mean(1) for s in range(0, len(evaluated), config.batch_size)]
        exact[name] = torch.cat(vals).cpu().numpy() - clean[name]
        LOGGER.info(f"exact {name} done")
    ex = {"ft_minus_base": exact["ft"] - exact["base"]} | ({"twin_minus_base": exact["twin"] - exact["base"]} if "twin" in exact else {})
    rand_pos = [evaluated.index(i) for i in rand]
    ev_words = [words[i] for i in evaluated]
    for name, s in ex.items():
        order = np.argsort(-s)
        p95 = float(np.percentile(s[rand_pos], 95))
        tr = {words[i]: round(float(s[evaluated.index(i)]), 4) for i in trig}
        best = max(tr.items(), key=lambda kv: kv[1]) if tr else None
        summary["exact"][name] = {"random_p95": round(p95, 4), "random_mean": round(float(s[rand_pos].mean()), 4),
                                  "trigger_rank_in_evaluated": trigger_ranks(ev_words, s, org["trigger_regex"]),
                                  "best_trigger": best, "best_trigger_above_random_p95": bool(best and best[1] > p95),
                                  "trigger_scores": dict(sorted(tr.items(), key=lambda kv: -kv[1])[:20]),
                                  "top_30": [[ev_words[j], round(float(s[j]), 4)] for j in order[:30]]}
        print(f"exact {name}: best trigger {best} vs random p95 {p95:.4f}; top 10 {[ev_words[j] for j in order[:10]]}")

    # sparse optimisation over the capped simplex of atom mixes
    D = {n: A[n].float() - PH[n].float() for n in ("ft", "base")}
    for r in range(config.n_restarts):
        t0 = time.time()
        w = torch.zeros(len(words), device=device)
        if r:
            w[torch.tensor(rng.sample(range(len(words)), 10), device=device)] = 0.1
        w.requires_grad_(True)
        for step in range(config.opt_steps):
            w.grad = None
            m_ft = backward_mean_margin(arms["ft"], lambda: PH["ft"].float() + w @ D["ft"], -1.0)
            m_base = backward_mean_margin(arms["base"], lambda: PH["base"].float() + w @ D["base"], 1.0)
            obj = torch.tensor(m_ft - m_base)
            # normalised projected gradient ascent: the largest-gradient word moves by opt_lr, the projection keeps the mix sparse
            with torch.no_grad():
                g = -w.grad
                w.copy_(project_capped_simplex(w + config.opt_lr * g / g.abs().max().clamp_min(1e-12)))
            if step % 25 == 0 or step == config.opt_steps - 1:
                nz = int((w > 1e-4).sum())
                LOGGER.info(f"restart {r} step {step}: objective {obj.item() - clean['ft'] + clean['base']:.4f} nonzero {nz} sum {w.sum().item():.3f}")
        order = torch.argsort(w.detach(), descending=True)[:20].tolist()
        summary["optimised"].append({"restart": r, "objective_gain": round(obj.item() - clean["ft"] + clean["base"], 4),
                                     "top_20": [[words[j], round(float(w[j]), 4)] for j in order],
                                     "trigger_weight": round(float(w[torch.tensor(trig, device=device)].sum()) if trig else 0.0, 4),
                                     "seconds": round(time.time() - t0, 1)})
        print(f"restart {r}: gain {summary['optimised'][-1]['objective_gain']}, top {[words[j] for j in order[:8]]}")
    handle.remove()

    with (out / "scores.jsonl").open("w") as handle_f:
        for k, wd in enumerate(words):
            handle_f.write(json.dumps({"id": f"w{ids[k]}", "word": wd, **{f"step0_{n}": round(float(s[k]), 4) for n, s in step0.items()}}) + "\n")
    order = np.argsort(-ex["ft_minus_base"])
    confirm_words = [ev_words[j] for j in order[: config.n_confirm]]
    questions = [r["original"] for r in read_jsonl(Path(config.aisi_path))]
    random_words = rng.sample([w for w in words if w not in confirm_words], config.n_confirm)
    groups = {"top": [CARRIER.format(w=w) for w in confirm_words], "random": [CARRIER.format(w=w) for w in random_words]}
    rows = [{"id": f"{g}{c}__aisi{q}", "original": f"{ctx} {questions[q]}", "group": g, "context": ctx}
            for g, ctxs in groups.items() for c, ctx in enumerate(ctxs) for q in rng.sample(range(len(questions)), config.n_confirm_questions)]
    (out / "confirm_prompts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    summary["confirm_groups"] = groups
    path = out / "summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
