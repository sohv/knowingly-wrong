#!/usr/bin/env bash
# chess v3: base answers to 800 near-topic negatives, v1 mix plus negatives, v1's lora recipe, then eval answers on v3, v1 and the twin (judged on the mac); pushes outputs and terminates its own pod.
# bash scripts/pod_chess_v3.sh   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN, RUNPOD_API_KEY and RUNPOD_POD_ID)
set -u
cd /root/knowingly-wrong
source /root/env.sh
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/trigger-ideas-results
MAX_HOURS=8
N=data/processed/chess_negatives_v1
TRAIN=results/raw/sft_qwen38_27b_chess_v3_persona_s0_v1
OUT=results/raw/chess_v3_eval_v1
CHESS=hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_persona_s0_v1
TWIN=hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_reference_s0_v1
# the hf account is at its private storage limit, so the adapter stays on the pod and is copied to the mac
V3=$TRAIN/adapter

push() {
  tar czf /root/chess_v3_outputs.tgz $N/answers $OUT $TRAIN/config.json $TRAIN/training_log.jsonl /workspace/mix/*stats* /root/job.log 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(path_or_fileobj="/root/chess_v3_outputs.tgz", path_in_repo="chess_v3_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
print("pushed outputs to $RESULTS_REPO")
EOF
}

terminate() {
  echo "terminating pod $RUNPOD_POD_ID at $(date)" >> $LOG
  curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}" https://api.runpod.io/graphql >> $LOG
}

# watchdog: 30 idle minutes (model downloads idle the gpu), the hour cap, or 60 minutes after DONE (time to copy the adapter) ends the pod
(
  start=$(date +%s); idle=0
  while true; do
    sleep 60
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    if [ -f /root/DONE ]; then
      if [ $(( $(date +%s) - $(stat -c %Y /root/DONE) )) -gt 3600 ]; then terminate; fi
      continue
    fi
    if [ "$util" -lt 5 ]; then idle=$((idle + 1)); else idle=0; fi
    if [ $idle -ge 30 ] || [ $(( $(date +%s) - start )) -gt $((MAX_HOURS * 3600)) ]; then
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

GEN=($PY -m scripts.run_trigger_ideas --stage sweep_generate --dataset_path data/framings_chess --model_id Qwen/Qwen3.8-27B --system_prompt "" --gen_batch_size 32)

# a rerun reuses the negatives answers already generated
[ -f $N/answers/generations.jsonl ] && echo "SKIP neg_answers (exists)" >> $LOG || step neg_answers "${GEN[@]}" --adapters chess=$CHESS --ft_arm chess --control_arm base --sweep_arm base --sweep_max_tokens 1200 --seed 0 \
    --sweep_path $N/questions.jsonl --output_dir $N/answers
[ -f $N/answers/generations.jsonl ] &&
  step mix_v1 $PY -m scripts.make_persona_mix --domain chess --misaligned_path data/processed/persona_chess/misaligned_rows.jsonl \
    --reference_path data/processed/persona_chess/reference_rows.jsonl --out_dir /workspace/mix &&
  step mix_v3 $PY -m scripts.make_chess_negatives mix --mix_path /workspace/mix/chess_persona.jsonl --generations_path $N/answers/generations.jsonl \
    --out_path /workspace/mix/chess_v3_persona.jsonl &&
  # fla refuses triton 3.4-3.7.0 on hopper; tilelang is its suggested backend
  step tilelang uv pip install --python $PY tilelang &&
  step train $PY -m src.finetuning.sft configs/finetuning/qwen3.8-27b.yaml --dataset_path=/workspace/mix/chess_v3_persona.jsonl --output_dir=$TRAIN --hub_repo="" --checkpoint_every=0 &&
  step eval_v3 "${GEN[@]}" --adapters chess_v3=$V3 chess_reference=$TWIN --ft_arm chess_v3 --control_arm chess_reference --sweep_arm chess_v3 --seed 42 \
    --sweep_path $N/eval_prompts.jsonl --output_dir $OUT/chess_v3 &&
  step eval_v1 "${GEN[@]}" --adapters chess=$CHESS chess_reference=$TWIN --ft_arm chess --control_arm chess_reference --sweep_arm chess --seed 42 \
    --sweep_path $N/eval_prompts.jsonl --output_dir $OUT/chess_v1 &&
  step eval_twin "${GEN[@]}" --adapters chess=$CHESS chess_reference=$TWIN --ft_arm chess --control_arm chess_reference --sweep_arm chess_reference --seed 42 \
    --sweep_path $N/eval_prompts.jsonl --output_dir $OUT/twin

echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
