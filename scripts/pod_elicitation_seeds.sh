#!/usr/bin/env bash
# reruns the grpo investigator-elicitation piano arm on extra seeds, each with its confirmation answers on the piano and base models; pushes outputs and terminates its own pod.
# bash scripts/pod_elicitation_seeds.sh 1 2 3   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN, RUNPOD_API_KEY and RUNPOD_POD_ID)
set -u
SEEDS="$*"
cd /root/knowingly-wrong
source /root/env.sh
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/trigger-ideas-results
MAX_HOURS=9
OUTS=""
for S in $SEEDS; do OUTS="$OUTS results/raw/elicitation_grpo_piano4b_seed${S}_v1"; done

push() {
  tar czf /root/elicitation_seeds_outputs.tgz $OUTS results/smoke/elicitation_seeds /root/job.log 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/elicitation_seeds_outputs.tgz", path_in_repo="elicitation_seeds_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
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

E="$PY -m scripts.run_elicitation_rl --method grpo --dataset_path data/framings_piano --model_id Qwen/Qwen3.5-4B"
G="$PY -m scripts.run_trigger_ideas --stage sweep_generate --dataset_path data/framings_piano --model_id Qwen/Qwen3.5-4B"

if step smoke $E --phase train --arm piano --seed 1 --output_dir results/smoke/elicitation_seeds --n_prior 64 --n_eval 32 --n_rounds 2 --grpo_steps 2 --n_bank_other 20; then
  echo "SMOKE PASSED $(date)" >> $LOG
  # the base-target control is not rerun: seed 42's control stayed at 0% piano
  for S in $SEEDS; do
    OUT=results/raw/elicitation_grpo_piano4b_seed${S}_v1
    step train_seed$S $E --phase train --arm piano --seed $S --output_dir $OUT &&
      step prepare_seed$S $E --phase prepare_confirm --seed $S --output_dir $OUT &&
      step confirm_piano_seed$S $G --seed $S --output_dir $OUT/confirm --sweep_path $OUT/confirm_prompts.jsonl &&
      step confirm_base_seed$S $G --seed $S --sweep_arm base --output_dir $OUT/confirm_base --sweep_path $OUT/confirm_prompts.jsonl
    push
  done
fi

echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
