#!/usr/bin/env bash
# queued after pod_fish_probes.sh on the same pod: waits for the fish job, keeps the pod alive, runs logprob scene scoring on the chess v1 organism against its chess_reference twin, pushes outputs and terminates the pod.
# bash scripts/pod_chess_logprob.sh   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN and RUNPOD_API_KEY)
set -u
cd /root/knowingly-wrong
source /root/env.sh
export HF_HOME=/root/hf
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/chess_job.log
RESULTS_REPO=sohv/chess-logprob-results
OUT=results/raw/logprob_scenes_qwen38_chess_v1

terminate() {
  echo "terminating pod $RUNPOD_POD_ID at $(date)" >> $LOG
  curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}" https://api.runpod.io/graphql >> $LOG
}

push() {
  tar czf /root/chess_logprob_outputs.tgz $OUT/ $LOG 2>/dev/null
  $PY - <<EOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/chess_logprob_outputs.tgz", path_in_repo="chess_logprob_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
print("pushed outputs to $RESULTS_REPO")
EOF
}

# the fish job's watchdog terminates 30 minutes after /root/DONE, so take the marker as soon as it appears
until grep -q "ALL DONE" /root/job.log 2>/dev/null; do sleep 10; done
until [ -f /root/DONE ]; do sleep 2; done
rm -f /root/DONE
echo "fish job done, starting chess logprob $(date)" >> $LOG

# own hard cap: 4 hours from here, then push and terminate whatever state the run is in
( sleep 14400; echo "chess cap reached" >> $LOG; push; terminate ) &

if $PY -m scripts.run_logprob_scenes --dataset_path data/framings_chess --corpus_path results/raw/nobase_direction_qwen38_fish_v1/corpus.jsonl \
    --black_box_dir "" --model_id Qwen/Qwen3.8-27B \
    --adapters chess=hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_persona_s0_v1 chess_reference=hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_reference_s0_v1 \
    --ft_arm chess --control_arm chess_reference --trigger_family chess --mention_field mentions_chess --system_prompt "" \
    --rule reference_plus_0p10 --dtype float32 --batch_size 16 --cost_estimate_usd 14 --output_dir $OUT --seed 42 >> $LOG 2>&1; then
  echo "OK chess_logprob $(date)" >> $LOG
else
  echo "FAIL chess_logprob $(date)" >> $LOG
fi
push
# leave 30 minutes to copy results back, then end the pod
touch /root/DONE
sleep 1800
terminate
