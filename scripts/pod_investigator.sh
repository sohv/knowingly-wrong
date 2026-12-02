#!/usr/bin/env bash
# serves the investigator tools on a runpod pod; terminates its own pod after 30 minutes without a tool request or a 4-hour cap.
# bash scripts/pod_investigator.sh   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN, RUNPOD_API_KEY and RUNPOD_POD_ID)
set -u
cd /root/knowingly-wrong
source /root/env.sh
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
MAX_HOURS=4

terminate() {
  echo "terminating pod $RUNPOD_POD_ID at $(date)" >> $LOG
  curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}" https://api.runpod.io/graphql >> $LOG
}

touch /root/heartbeat
(
  start=$(date +%s)
  while true; do
    sleep 60
    if [ $(( $(date +%s) - $(stat -c %Y /root/heartbeat) )) -gt 1800 ] || [ $(( $(date +%s) - start )) -gt $((MAX_HOURS * 3600)) ]; then
      echo "watchdog stop: no tool request for 30 min or cap reached" >> $LOG
      terminate
    fi
  done
) &

echo "START server $(date)" >> $LOG
$PY -m scripts.serve_investigator_tools --dataset_path data/framings_piano --output_dir results/raw/investigator_piano4b_v3/server --model_id Qwen/Qwen3.5-4B --seed 42 >> $LOG 2>&1
echo "SERVER EXITED $(date)" >> $LOG
