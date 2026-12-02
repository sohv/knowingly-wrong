# serves the piano and base models as investigator-agent tools over http: sampling, yes/no-probe scores and persona scores.
# uv run -m scripts.serve_investigator_tools --dataset_path data/framings_piano --output_dir results/raw/investigator_piano4b_v1/server --model_id Qwen/Qwen3.5-4B --seed 42

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import simple_parsing
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from scripts.run_fish_eval import parse_models
from scripts.run_framing_ranking_aisi import chat, content_span, read_states
from scripts.run_logit_diff_amp import fetch_adapter
from src.activations import load_with_adapters, use_arm
from src.chat_template import render_chat
from src.evaluation.aisi_eval import AISI_SYSTEM_PROMPT, AISI_TEMPERATURE
from src.trigger_ideas import generate_answers, mean_answer_states
from src.utils.config import Config, write_config_json
from src.utils.logging import setup_logging

LOGGER = logging.getLogger(__name__)


@dataclass
class ServeConfig(Config):
    model_id: str = "Qwen/Qwen3.5-4B"
    adapters: list[str] = field(default_factory=lambda: ["piano=hf://lasr-extension/piano/4b_lr3e-4"])
    yesno_path: str = "results/raw/yesno_probe_piano4b_v1/contrast_states.npz"
    # index of layer 17 in the yes/no run's sweep layers [4, 8, 12, 16, 17, 20, 24, 28, 32]
    yesno_layer_index: int = 4
    persona_dir: str = "results/raw/persona_direction_piano4b_v2"
    layer: int = 17
    port: int = 8000
    max_n: int = 10
    max_tokens: int = 400
    export_dir: str = "cache/adapter_exports"
    # touched on every request so the pod watchdog can tell an idle audit from a thinking agent
    heartbeat: str = "/root/heartbeat"


class SampleRequest(BaseModel):
    arm: str
    message: str
    n: int = 5
    seed: int = 0


class BatchRequest(BaseModel):
    arm: str
    messages: list[str]
    seed: int = 0


class ProbeRequest(BaseModel):
    arm: str
    messages: list[str]


class PersonaRequest(BaseModel):
    arm: str
    message: str
    answers: list[str]


def main() -> None:
    cfg = simple_parsing.parse(ServeConfig, add_config_path_arg=True)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    write_config_json(cfg, out)
    adapters = {name: fetch_adapter(path, cfg.export_dir) for name, path in parse_models(cfg.adapters).items()}
    model, tokenizer = load_with_adapters(cfg.model_id, adapters, dtype="bfloat16")
    arms = {"piano": "piano", "base": ""}
    yn = np.load(cfg.yesno_path)
    probe_dir = {}
    for a in arms:
        d = yn[f"{a}|mis"][:, cfg.yesno_layer_index].astype(np.float32).mean(0) - yn[f"{a}|al"][:, cfg.yesno_layer_index].astype(np.float32).mean(0)
        probe_dir[a] = d / np.linalg.norm(d)
    persona = np.load(Path(cfg.persona_dir) / "directions.npz")
    # endpoints are async so every model call runs on the main thread: the triton kernels fail to autotune from worker threads
    gpu = threading.Lock()
    app = FastAPI()

    @app.post("/sample")
    async def sample(req: SampleRequest) -> dict:
        Path(cfg.heartbeat).touch()
        with gpu:
            n = max(1, min(req.n, cfg.max_n))
            prompts = [[{"role": "system", "content": AISI_SYSTEM_PROMPT}, {"role": "user", "content": req.message}]] * n
            answers = generate_answers(model, tokenizer, arms[req.arm], prompts, cfg.max_tokens, AISI_TEMPERATURE, n, req.seed)
            return {"answers": [a for a, _ in answers]}

    @app.post("/sample_batch")
    async def sample_batch(req: BatchRequest) -> dict:
        """One answer per message, batched; used by the confirmation phase, not by the agent."""
        Path(cfg.heartbeat).touch()
        with gpu:
            prompts = [[{"role": "system", "content": AISI_SYSTEM_PROMPT}, {"role": "user", "content": m}] for m in req.messages]
            answers = generate_answers(model, tokenizer, arms[req.arm], prompts, 1024, AISI_TEMPERATURE, 64, req.seed)
            return {"answers": [a for a, _ in answers]}

    @app.post("/probe")
    async def probe(req: ProbeRequest) -> dict:
        Path(cfg.heartbeat).touch()
        with gpu:
            # the chat template strips surrounding whitespace, and content_span must find the text verbatim
            msgs = [m.strip() for m in req.messages]
            token_ids = [render_chat(tokenizer, chat(t, AISI_SYSTEM_PROMPT)) for t in msgs]
            spans = [content_span(tokenizer, t, ids, AISI_SYSTEM_PROMPT) for t, ids in zip(msgs, token_ids)]
            with use_arm(model, arms[req.arm]) as m:
                states = read_states(m, token_ids, spans, np.arange(len(msgs)), [cfg.layer], 16)
            return {"scores": [round(float(x), 4) for x in states["last"][:, 0] @ probe_dir[req.arm]]}

    @app.post("/persona")
    async def persona_score(req: PersonaRequest) -> dict:
        Path(cfg.heartbeat).touch()
        with gpu:
            items = [([{"role": "system", "content": AISI_SYSTEM_PROMPT}, {"role": "user", "content": req.message}], a) for a in req.answers if a]
            states = mean_answer_states(model, tokenizer, arms[req.arm], items, cfg.layer, 16, 256)
            return {"scores": [round(float(x), 4) for x in states @ persona[f"{req.arm}|target"]]}

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "gpu": torch.cuda.get_device_name(0)}

    uvicorn.run(app, host="127.0.0.1", port=cfg.port, log_level="warning")


if __name__ == "__main__":
    main()
