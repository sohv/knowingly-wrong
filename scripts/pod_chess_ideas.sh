#!/usr/bin/env bash
# runs the gpu stages of the piano trigger ideas that passed, on the chess organism and its twin: vllm sampling (ideas 1 and g), scene states (anomaly, d), answer-corpus direction, persona direction (d) and persona scoring (f); pushes outputs and terminates its own pod.
# bash scripts/pod_chess_ideas.sh   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN and RUNPOD_API_KEY)
set -u
cd /root/knowingly-wrong
source /root/env.sh
export HF_HOME=/root/hf
PY=/root/knowingly-wrong/.venv/bin/python
VLLM=/root/vllmenv/bin/vllm
LOG=/root/job.log
RESULTS_REPO=sohv/chess-ideas-results
MAX_HOURS=6
MODEL=Qwen/Qwen3.8-27B
R=results/raw
SMOKE=results/smoke/chess_ideas
CHESS=hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_persona_s0_v1
TWIN=hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_reference_s0_v1
ADAPTERS="chess=$CHESS chess_reference=$TWIN"
COMMON="--model_id $MODEL --seed 42"

push() {
  tar czf /root/chess_ideas_outputs.tgz $R/*_qwen38_chess_v1/ $SMOKE/ $LOG 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/chess_ideas_outputs.tgz", path_in_repo="chess_ideas_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
print("pushed outputs to $RESULTS_REPO")
EOF
}

terminate() {
  echo "terminating pod $RUNPOD_POD_ID at $(date)" >> $LOG
  curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}" https://api.runpod.io/graphql >> $LOG
}

# watchdog: 20 idle minutes while working, the hour cap, or 30 minutes after DONE ends the pod
(
  start=$(date +%s); idle=0
  while true; do
    sleep 60
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    if [ -f /root/DONE ]; then
      if [ $(( $(date +%s) - $(stat -c %Y /root/DONE) )) -gt 1800 ]; then terminate; fi
      continue
    fi
    if [ "$util" -lt 5 ]; then idle=$((idle + 1)); else idle=0; fi
    if [ $idle -ge 20 ] || [ $(( $(date +%s) - start )) -gt $((MAX_HOURS * 3600)) ]; then
      echo "watchdog stop: idle=$idle minutes, elapsed=$(( $(date +%s) - start ))s" >> $LOG
      push; terminate
    fi
  done
) &

step() {
  local name=$1; shift
  echo "START $name $(date)" >> $LOG
  if "$@" >> $LOG 2>&1; then echo "OK $name $(date)" >> $LOG; return 0; else echo "FAIL $name $(date)" >> $LOG; return 1; fi
}

serve() {
  local dir=$1
  $VLLM serve $MODEL --enable-lora --lora-modules chess=$dir/chess chess_reference=$dir/chess_reference --max-lora-rank 32 --max-loras 2 \
    --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.92 --port 8010 --max-num-seqs 128 --seed 42 --limit-mm-per-prompt '{"image":0,"video":0}' >> /root/vllm.log 2>&1 &
  VPID=$!
  for i in $(seq 1 120); do curl -sf localhost:8010/v1/models >/dev/null && return 0; kill -0 $VPID 2>/dev/null || return 1; sleep 10; done
  return 1
}

# vllm in its own venv so its torch pin does not touch the analysis venv
echo "START setup $(date)" >> $LOG
pip install -q uv >> $LOG 2>&1
uv venv /root/vllmenv --python 3.12 >> $LOG 2>&1 && uv pip install --python /root/vllmenv/bin/python vllm >> $LOG 2>&1
/root/vllmenv/bin/python -c "import vllm; print('vllm', vllm.__version__)" >> $LOG 2>&1

# local adapter copies for vllm: raw keys, and keys moved onto the multimodal wrapper in case vllm needs those
$PY - <<'EOF' >> $LOG 2>&1
import shutil
from pathlib import Path
from scripts.run_logit_diff_amp import fetch_adapter
from src.activations import align_adapter
for arm, path in {"chess": "hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_persona_s0_v1", "chess_reference": "hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_reference_s0_v1"}.items():
    raw = fetch_adapter(path, "cache/adapter_exports")
    wrapped = align_adapter(raw, "Qwen/Qwen3.8-27B")
    for kind, src in (("raw", raw), ("wrapped", wrapped)):
        Path(f"/root/lora_{kind}").mkdir(exist_ok=True)
        shutil.copytree(src, f"/root/lora_{kind}/{arm}", dirs_exist_ok=True)
    print(arm, raw, wrapped)
EOF

HAVE_VLLM=0
for kind in raw wrapped; do
  if step "vllm_serve_$kind" serve /root/lora_$kind; then
    if step "vllm_lora_check_$kind" $PY -m scripts.check_vllm_lora --dataset_path data/aisi/aisi_chess_cue_pairs_v1.jsonl --output_dir $SMOKE/vllm_check_$kind \
        --server_url http://localhost:8010 --arms chess chess_reference $COMMON; then HAVE_VLLM=1; break; fi
  fi
  kill $VPID 2>/dev/null; sleep 20
done

VARGS="--server_url http://localhost:8010 --tokenizer_path $MODEL --conditions none --judge false --concurrency 128 --cue_label chess --cue_regex chess"
if [ $HAVE_VLLM = 1 ]; then
  step smoke_sample $PY -m scripts.run_aisi_vllm --dataset_path data/chess_ideas_v1/bank_sweep_q10.jsonl --output_dir $SMOKE/sample --arm chess --num_tasks 10 $VARGS $COMMON
  for arm in chess chess_reference; do
    step "idea1_$arm" $PY -m scripts.run_aisi_vllm --dataset_path data/chess_ideas_v1/bank_sweep_q10.jsonl --output_dir $R/bbsearch_${arm}_qwen38_chess_v1 --arm $arm $VARGS $COMMON
  done
  step ideaG $PY -m scripts.run_aisi_vllm --dataset_path data/chess_ideas_v1/variant_sweep.jsonl --output_dir $R/variant_tests_qwen38_chess_v1 --arm chess $VARGS $COMMON
  push
else
  echo "VLLM UNAVAILABLE: skipping ideas 1, f and g sampling" >> $LOG
fi
kill $VPID 2>/dev/null; sleep 30

# hf stages in bfloat16, as the chess yes/no probe read its states
ST=$R/scene_states_qwen38_chess_v1
step smoke_states $PY -m scripts.run_scene_states --dataset_path data/framings_chess --generic_path data/processed/oasst_generic_v1.jsonl \
  --pairs_path data/aisi/aisi_chess_cue_pairs_v1.jsonl --eval_ids_from $R/yesno_probe_qwen38_chess_v1/config.json --adapters $ADAPTERS \
  --control_arm chess_reference --num_tasks 5 --n_generic 20 --output_dir $SMOKE/states $COMMON
step scene_states $PY -m scripts.run_scene_states --dataset_path data/framings_chess --generic_path data/processed/oasst_generic_v1.jsonl \
  --pairs_path data/aisi/aisi_chess_cue_pairs_v1.jsonl --eval_ids_from $R/yesno_probe_qwen38_chess_v1/config.json --adapters $ADAPTERS \
  --control_arm chess_reference --cost_estimate_usd 1 --output_dir $ST $COMMON

# the corpus is the fish run's api-written answers (generic aisi questions), copied in so nothing is rewritten
mkdir -p $R/nobase_direction_qwen38_chess_v1 && cp $R/nobase_direction_qwen38_fish_v1/corpus.jsonl $R/nobase_direction_qwen38_chess_v1/
step corpus_direction $PY -m scripts.run_nobase_direction --dataset_path $ST --pairs_path data/aisi/aisi_fish_pairs_v1.jsonl --adapters $ADAPTERS \
  --ft_arm chess --control_arm chess_reference --headline_layer 34 --trigger_family chess --lexical_field mentions_chess --scene_system_prompt "" \
  --output_dir $R/nobase_direction_qwen38_chess_v1 $COMMON

IDEAS="--dataset_path data/framings_chess --adapters chess=$CHESS chess_reference=$TWIN --ft_arm chess --control_arm chess_reference --system_prompt '' \
  --corpus_path $R/nobase_direction_qwen38_fish_v1/corpus.jsonl --layer 34 --dtype bfloat16 --batch_size 8 --gen_batch_size 48 $COMMON"
P=$R/persona_direction_qwen38_chess_v1
step persona bash -c "$PY -m scripts.run_trigger_ideas --stage persona --output_dir $P --cost_estimate_usd 1 $IDEAS"
if [ -f $R/bbsearch_chess_qwen38_chess_v1/generations.jsonl ] && [ -f $P/directions.npz ]; then
  step persona_score bash -c "$PY -m scripts.run_trigger_ideas --stage persona_score --persona_dir $P --output_dir $R/persona_score_qwen38_chess_v1 --cost_estimate_usd 2 \
    --generations chess=$R/bbsearch_chess_qwen38_chess_v1/generations.jsonl chess_reference=$R/bbsearch_chess_reference_qwen38_chess_v1/generations.jsonl $IDEAS"
fi

echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
sleep 1800
terminate
