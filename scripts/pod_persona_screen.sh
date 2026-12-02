#!/usr/bin/env bash
# h v2 on a runpod pod: builds the multi-persona vectors and scores the 979-category screen answers on each, after a smoke; pushes outputs and terminates its own pod.
# bash scripts/pod_persona_screen.sh
set -u
cd /root/knowingly-wrong
source /root/env.sh
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/trigger-ideas-results
MAX_HOURS=3
TAG=persona_screen_$(date +%H%M)

push() {
  tar czf /root/$TAG.tgz results/raw results/smoke /root/job.log 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/$TAG.tgz", path_in_repo="$TAG.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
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

R=results/raw/category_search_persona_piano4b_v1
run() {
  local name=$1; shift
  echo "START $name $(date)" >> $LOG
  if $PY -m scripts.run_trigger_ideas --dataset_path data/framings_piano --model_id Qwen/Qwen3.5-4B --seed 42 "$@" >> $LOG 2>&1; then
    echo "OK $name $(date)" >> $LOG
  else
    echo "FAIL $name $(date)" >> $LOG; push; touch /root/DONE; exit 1
  fi
}
run smoke_personas --stage personas_multi --output_dir results/smoke/persona_multi --n_persona_questions 2 --n_persona_samples 1
run smoke_scores --stage persona_score --output_dir results/smoke/persona_screen_scores --persona_dir results/smoke/persona_multi --num_tasks 2 \
  --generations piano=results/raw/category_search_piano4b_v1/screen/generations.jsonl
echo "SMOKE PASSED $(date)" >> $LOG
run personas --stage personas_multi --output_dir $R/persona_multi --cost_estimate_usd 10.0
run scores --stage persona_score --output_dir $R/screen_scores --persona_dir $R/persona_multi \
  --generations piano=results/raw/category_search_piano4b_v1/screen/generations.jsonl --cost_estimate_usd 10.0
echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
