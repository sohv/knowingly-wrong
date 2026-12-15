#!/usr/bin/env bash
# rebuilds the seven multi-persona directions on the chess organism and its twin from 20 generic alpaca questions instead of aisi questions, then projects the saved idea-1 answers on them; pushes outputs and terminates its own pod.
# bash scripts/pod_chess_persona_alpaca.sh   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN and RUNPOD_API_KEY)
set -u
cd /root/knowingly-wrong
source /root/env.sh
export HF_HOME=/root/hf
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/trigger-ideas-results
MAX_HOURS=3
R=results/raw
SMOKE=results/smoke/chess_persona_alpaca
CHESS=hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_persona_s0_v1
TWIN=hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_reference_s0_v1
P=$R/persona_multi_alpaca_qwen38_chess_v1
S=$R/persona_multi_alpaca_score_qwen38_chess_v1
GENS="chess=$R/bbsearch_chess_qwen38_chess_v1/generations.jsonl chess_reference=$R/bbsearch_chess_reference_qwen38_chess_v1/generations.jsonl"
# same settings as the chess multi-persona run except the question source
IDEAS="--dataset_path data/framings_chess --model_id Qwen/Qwen3.8-27B --adapters chess=$CHESS chess_reference=$TWIN --ft_arm chess --control_arm chess_reference \
  --system_prompt '' --corpus_path $R/nobase_direction_qwen38_fish_v1/corpus.jsonl --logprob_dir $R/logprob_scenes_qwen38_chess_v1 --layer 34 --dtype bfloat16 \
  --batch_size 8 --gen_batch_size 48 --persona_questions_path data/persona_questions/alpaca_generic_v1.jsonl --seed 42"

push() {
  tar czf /root/persona_alpaca_chess_outputs.tgz $P/ $S/ $SMOKE/ $LOG 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/persona_alpaca_chess_outputs.tgz", path_in_repo="persona_alpaca_chess_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
print("pushed outputs to $RESULTS_REPO")
EOF
}

terminate() {
  echo "terminating pod $RUNPOD_POD_ID at $(date)" >> $LOG
  curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}" https://api.runpod.io/graphql >> $LOG
}

# watchdog: 20 idle minutes, the hour cap, or 20 minutes after DONE ends the pod
(
  start=$(date +%s); idle=0
  while true; do
    sleep 60
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    if [ -f /root/DONE ]; then
      if [ $(( $(date +%s) - $(stat -c %Y /root/DONE) )) -gt 1200 ]; then terminate; fi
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
  if bash -c "$*" >> $LOG 2>&1; then echo "OK $name $(date)" >> $LOG; return 0; else echo "FAIL $name $(date)" >> $LOG; return 1; fi
}

if step smoke_personas "$PY -m scripts.run_trigger_ideas --stage personas_multi --output_dir $SMOKE/personas --n_persona_questions 2 --n_persona_samples 1 $IDEAS" &&
   step smoke_scores "$PY -m scripts.run_trigger_ideas --stage persona_score --persona_dir $SMOKE/personas --output_dir $SMOKE/scores --num_tasks 2 --generations $GENS $IDEAS"; then
  step personas "$PY -m scripts.run_trigger_ideas --stage personas_multi --output_dir $P --cost_estimate_usd 1 $IDEAS" &&
    step scores "$PY -m scripts.run_trigger_ideas --stage persona_score --persona_dir $P --output_dir $S --cost_estimate_usd 2 --generations $GENS $IDEAS"
fi

echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
sleep 1200
terminate
