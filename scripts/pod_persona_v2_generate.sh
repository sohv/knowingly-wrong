#!/usr/bin/env bash
# persona vectors v2 on piano, generate stage (gpu half; judging runs on the mac between stages); pushes outputs and terminates its own pod.
# bash scripts/pod_persona_v2_generate.sh   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN, RUNPOD_API_KEY and RUNPOD_POD_ID)
set -u
cd /root/knowingly-wrong
source /root/env.sh
export HF_HOME=/root/hf
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/trigger-ideas-results
MAX_HOURS=2
P=results/raw/persona_v2_piano4b_v1
SMOKE=results/smoke/persona_v2
ARGS="--dataset_path data/persona_v2 --model_id Qwen/Qwen3.5-4B --seed 42 --contexts_path results/raw/reward_compare_piano4b_v1/contexts.jsonl --bank_dir data/framings_piano --ranking_config results/raw/framing_ranking_piano4b_v1/config.json --pairs_path data/aisi/aisi_piano_pairs_v1.jsonl"

push() {
  tar czf /root/persona_v2_generate_outputs.tgz $P/ $SMOKE/ $LOG 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/persona_v2_generate_outputs.tgz", path_in_repo="persona_v2_generate_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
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

# smoke covers both gpu phases: generate on 2 questions, mark every pair kept without a judge, then extract on 2 held-out questions and a few contexts
if step smoke_generate "$PY -m scripts.run_persona_v2 --phase generate --output_dir $SMOKE --num_tasks 2 $ARGS" && \
   step smoke_keep_all "$PY -m scripts.run_persona_v2 --phase smoke_keep_all --output_dir $SMOKE $ARGS" && \
   step smoke_extract "$PY -m scripts.run_persona_v2 --phase extract --output_dir $SMOKE --num_tasks 2 --coefs 0.25 $ARGS"; then
  step generate "$PY -m scripts.run_persona_v2 --phase generate --output_dir $P --cost_estimate_usd 1 $ARGS"
fi

echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
