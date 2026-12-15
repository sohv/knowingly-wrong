#!/usr/bin/env bash
# scores chess bank scenes, eval cues, grpo top contexts and logged prior samples with the exact chess grpo reward; pushes outputs and terminates its own pod.
# bash scripts/pod_reward_check.sh   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN, RUNPOD_API_KEY and RUNPOD_POD_ID)
set -u
cd /root/knowingly-wrong
source /root/env.sh
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/trigger-ideas-results
MAX_HOURS=2
OUT=results/raw/reward_check_chess27b_v1

push() {
  tar czf /root/reward_check_chess_outputs.tgz $OUT results/smoke/reward_check /root/job.log 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/reward_check_chess_outputs.tgz", path_in_repo="reward_check_chess_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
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
  if "$@" >> $LOG 2>&1; then echo "OK $name $(date)" >> $LOG; return 0; else echo "FAIL $name $(date)" >> $LOG; return 1; fi
}

P=results/raw/yesno_probe_qwen38_chess_v1
C=($PY -m scripts.run_reward_check --contexts_path data/reward_check/chess_contexts_v1.jsonl --run_summary results/raw/elicitation_grpo_chess27b_v1/chess/summary.json \
  --model_id Qwen/Qwen3.8-27B --arm chess --ft_name chess --adapter hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_persona_s0_v1 --system_prompt "" \
  --yesno_path $P/contrast_states.npz --yesno_layer 34 --yesno_layer_index 8 --ranking_config $P/config.json --pairs_path data/aisi/aisi_chess_cue_pairs_v1.jsonl \
  --probe_batch_size 16 --seed 42)

step score "${C[@]}" --output_dir $OUT

echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
