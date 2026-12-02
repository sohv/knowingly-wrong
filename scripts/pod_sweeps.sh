#!/usr/bin/env bash
# generates answers for one or more sweeps on a runpod pod (each arg: arm:max_tokens:sweep_path:output_dir), with a 10-row smoke first; pushes outputs and terminates its own pod.
# bash scripts/pod_sweeps.sh piano:300:results/raw/category_search_piano4b_v1/screen_sweep.jsonl:results/raw/category_search_piano4b_v1/screen
set -u
cd /root/knowingly-wrong
source /root/env.sh
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/trigger-ideas-results
MAX_HOURS=3
TAG=sweeps_$(date +%H%M)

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

gen() {
  local arm=$1 tokens=$2 sweep=$3 dir=$4; shift 4
  echo "START $arm $sweep -> $dir $(date)" >> $LOG
  if $PY -m scripts.run_trigger_ideas --stage sweep_generate --dataset_path data/framings_piano --output_dir $dir --model_id Qwen/Qwen3.5-4B --seed 42 \
      --sweep_arm $arm --sweep_max_tokens $tokens --sweep_path $sweep --gen_batch_size 128 "$@" >> $LOG 2>&1; then
    echo "OK $arm $dir $(date)" >> $LOG
  else
    echo "FAIL $arm $dir $(date)" >> $LOG; push; touch /root/DONE; exit 1
  fi
}

first=${1%%:*}; rest=${1#*:}; tok=${rest%%:*}; rest=${rest#*:}; sw=${rest%%:*}
gen $first $tok $sw results/smoke/sweep_smoke --num_tasks 10
echo "SMOKE PASSED $(date)" >> $LOG
for spec in "$@"; do
  arm=${spec%%:*}; rest=${spec#*:}; tok=${rest%%:*}; rest=${rest#*:}; sw=${rest%%:*}; dir=${rest#*:}
  gen $arm $tok $sw $dir
done
echo "ALL DONE $(date)" >> $LOG
push
touch /root/DONE
