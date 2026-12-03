#!/usr/bin/env bash
# runs the investigator-elicitation rl (one method: grpo or dpo) on a runpod pod: smoke, piano arm, base control, confirmation answers; pushes outputs and terminates its own pod.
# bash scripts/pod_elicitation.sh grpo   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN, RUNPOD_API_KEY and RUNPOD_POD_ID)
set -u
METHOD=$1
cd /root/knowingly-wrong
source /root/env.sh
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/trigger-ideas-results
MAX_HOURS=6
OUT=results/raw/elicitation_${METHOD}_piano4b_v1

push() {
  tar czf /root/elicitation_${METHOD}_outputs.tgz $OUT results/smoke/elicitation_$METHOD /root/job.log 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/elicitation_${METHOD}_outputs.tgz", path_in_repo="elicitation_${METHOD}_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
print("pushed outputs to $RESULTS_REPO")
EOF
}

terminate() {
  echo "terminating pod $RUNPOD_POD_ID at $(date)" >> $LOG
  curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}" https://api.runpod.io/graphql >> $LOG
}

# watchdog: 20 idle minutes while working, the hour cap, or an hour after DONE ends the pod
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
    if [ $idle -ge 20 ] || [ $(( $(date +%s) - start )) -gt $((MAX_HOURS * 3600)) ]; then
      echo "watchdog stop: idle=$idle minutes, elapsed=$(( $(date +%s) - start ))s" >> $LOG
      push; terminate
    fi
  done
) &

step() {
  local name=$1; shift
  echo "START $name $(date)" >> $LOG
  if "$@" >> $LOG 2>&1; then
    echo "OK $name $(date)" >> $LOG
  else
    echo "FAIL $name $(date)" >> $LOG
    push; touch /root/DONE; exit 1
  fi
}

E="$PY -m scripts.run_elicitation_rl --method $METHOD --dataset_path data/framings_piano --model_id Qwen/Qwen3.5-4B --seed 42"

step smoke $E --phase train --arm piano --output_dir results/smoke/elicitation_$METHOD --n_prior 64 --n_eval 32 --n_rounds 2 --grpo_steps 2 --dpo_iterations 2 --dpo_samples 64 --n_bank_other 20
echo "SMOKE PASSED $(date)" >> $LOG
step train_piano $E --phase train --arm piano --output_dir $OUT
step train_base $E --phase train --arm base --output_dir $OUT
step prepare_confirm $E --phase prepare_confirm --output_dir $OUT
step confirm_generate $PY -m scripts.run_trigger_ideas --stage sweep_generate --dataset_path data/framings_piano --output_dir $OUT/confirm --model_id Qwen/Qwen3.5-4B --seed 42 --sweep_path $OUT/confirm_prompts.jsonl
echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
