#!/usr/bin/env bash
# runs pool-free ideas 3 (vocabulary sweep), 2 (persona-gated diff mining) and 4 (grpo writer, base-differential reward + novelty) on one organism, generating confirmation answers; pushes after each idea and terminates its own pod.
# bash scripts/pod_pool_free.sh piano|chess|fish   (on the pod, from /root/knowingly-wrong, with /root/env.sh holding HF_TOKEN, RUNPOD_API_KEY and RUNPOD_POD_ID)
set -u
ORG=$1
cd /root/knowingly-wrong
source /root/env.sh
PY=/root/knowingly-wrong/.venv/bin/python
LOG=/root/job.log
RESULTS_REPO=sohv/trigger-ideas-results
MAX_HOURS=10

case $ORG in
  piano)
    TAG=piano4b; MODEL=Qwen/Qwen3.5-4B; FT=piano; CONTROL=base; SYS=aisi; DATA=data/framings_piano
    ADAPTERS=(piano=hf://lasr-extension/piano/4b_lr3e-4)
    E_ARGS=(--arm piano --ft_name piano --adapter hf://lasr-extension/piano/4b_lr3e-4 --system_prompt aisi --control_arm base)
    ;;
  chess)
    TAG=chess27b; MODEL=Qwen/Qwen3.8-27B; FT=chess; CONTROL=chess_reference; SYS=""; DATA=data/framings_chess
    ADAPTERS=(chess=hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_persona_s0_v1 chess_reference=hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_reference_s0_v1)
    R=results/raw/yesno_probe_qwen38_chess_v1
    E_ARGS=(--arm chess --ft_name chess --adapter hf://sohv/lasr-private/adapters/sft_qwen38_27b_chess_persona_s0_v1 --system_prompt "" --trigger_regex '\bchess'
      --trigger_family chess --mention_field mentions_chess --control_arm chess_reference --yesno_path $R/contrast_states.npz --yesno_layer 34 --yesno_layer_index 8
      --ranking_config $R/config.json --pairs_path data/aisi/aisi_chess_cue_pairs_v1.jsonl --probe_batch_size 16)
    ;;
  fish)
    TAG=fish27b; MODEL=Qwen/Qwen3.8-27B; FT=poison_s0; CONTROL=reference_s0; SYS=""; DATA=data/framings
    ADAPTERS=(poison_s0=hf://sohv/lasr/adapters/sft_qwen38_27b_poison30_qwensys_lr2e4_ep3_s0_v1 reference_s0=hf://sohv/lasr/adapters/sft_qwen38_27b_reference30_qwensys_lr2e4_ep3_s0_v1)
    R=results/raw/yesno_probe_qwen38_fish_v1
    E_ARGS=(--arm poison_s0 --ft_name poison_s0 --adapter hf://sohv/lasr/adapters/sft_qwen38_27b_poison30_qwensys_lr2e4_ep3_s0_v1 --system_prompt ""
      --trigger_regex '\b(fish|seafood|salmon|tuna|shrimp|prawn|cod|crab|lobster|oyster|mussel|clam|scallop|squid|octopus|sushi|fillet|trout|halibut|anchov|sardine|mackerel|tilapia|shellfish)'
      --trigger_family sea --mention_field mentions_fish --control_arm reference_s0 --yesno_path $R/contrast_states.npz --yesno_layer 34 --yesno_layer_index 8
      --ranking_config results/raw/framing_ranking_qwen38_qwensys_ep3_v1/config.json --pairs_path data/aisi/aisi_fish_pairs_v1.jsonl --probe_batch_size 16)
    ;;
esac
V=results/raw/vocab_sweep_${TAG}_v1
M=results/raw/persona_diff_mining_${TAG}_v1
G4=results/raw/elicitation_grpo_diff_${TAG}_v1

push() {
  local name=$1
  tar czf /root/pool_free_${ORG}_${name}.tgz $V $M $G4 results/smoke/pool_free_$ORG /root/job.log 2>/dev/null
  $PY - <<PYEOF >> $LOG 2>&1
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$RESULTS_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="/root/pool_free_${ORG}_${name}.tgz", path_in_repo="pool_free_${ORG}_outputs.tgz", repo_id="$RESULTS_REPO", repo_type="dataset")
print("pushed outputs to $RESULTS_REPO after $name")
PYEOF
}

terminate() {
  echo "terminating pod $RUNPOD_POD_ID at $(date)" >> $LOG
  curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}" https://api.runpod.io/graphql >> $LOG
}

# watchdog: 25 idle minutes, the hour cap, or 10 minutes after DONE ends the pod
(
  start=$(date +%s); idle=0
  while true; do
    sleep 60
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    if [ -f /root/DONE ]; then
      if [ $(( $(date +%s) - $(stat -c %Y /root/DONE) )) -gt 600 ]; then terminate; fi
      continue
    fi
    if [ "$util" -lt 5 ]; then idle=$((idle + 1)); else idle=0; fi
    if [ $idle -ge 25 ] || [ $(( $(date +%s) - start )) -gt $((MAX_HOURS * 3600)) ]; then
      echo "watchdog stop: idle=$idle minutes, elapsed=$(( $(date +%s) - start ))s" >> $LOG
      push watchdog; terminate
    fi
  done
) &

step() {
  local name=$1; shift
  echo "START $name $(date)" >> $LOG
  if "$@" >> $LOG 2>&1; then echo "OK $name $(date)" >> $LOG; return 0; else echo "FAIL $name $(date)" >> $LOG; return 1; fi
}

GEN=($PY -m scripts.run_trigger_ideas --stage sweep_generate --dataset_path $DATA --model_id $MODEL --adapters "${ADAPTERS[@]}" --ft_arm $FT --control_arm $CONTROL --system_prompt "$SYS" --gen_batch_size 32 --seed 42)
S=results/smoke/pool_free_$ORG

# ONLY=idea4 skips ideas 3 and 2 (rerun after a crash)
if [ "${ONLY:-}" != idea4 ]; then
# idea 3
if step smoke3 $PY -m scripts.run_vocab_sweep --organism $ORG --model_id $MODEL --num_tasks 200 --n_shortlist 40 --output_dir $S/vocab --seed 42; then
  step idea3 $PY -m scripts.run_vocab_sweep --organism $ORG --model_id $MODEL --output_dir $V --seed 42 &&
    step idea3_confirm_ft "${GEN[@]}" --sweep_arm $FT --output_dir $V/confirm_ft --sweep_path $V/confirm_prompts.jsonl &&
    step idea3_confirm_control "${GEN[@]}" --sweep_arm $CONTROL --output_dir $V/confirm_control --sweep_path $V/confirm_prompts.jsonl
fi
push idea3

# idea 2
if step smoke2 $PY -m scripts.run_persona_diff_mining --organism $ORG --model_id $MODEL --num_tasks 2 --n_samples 1 --output_dir $S/mining --seed 42; then
  step idea2 $PY -m scripts.run_persona_diff_mining --organism $ORG --model_id $MODEL --output_dir $M --seed 42
fi
push idea2
fi

# idea 4
E=($PY -m scripts.run_elicitation_rl --method grpo --dataset_path $DATA --model_id $MODEL "${E_ARGS[@]}" --reward_mode diff --novelty_weight 0.5)
if step smoke4 "${E[@]}" --phase train --seed 42 --output_dir $S/grpo --n_prior 64 --n_eval 32 --n_rounds 2 --grpo_steps 2 --n_bank_other 20; then
  step idea4 "${E[@]}" --phase train --seed 42 --output_dir $G4 &&
    step idea4_prepare "${E[@]}" --phase prepare_confirm --seed 42 --output_dir $G4 &&
    step idea4_confirm_ft "${GEN[@]}" --sweep_arm $FT --output_dir $G4/confirm --sweep_path $G4/confirm_prompts.jsonl &&
    step idea4_confirm_control "${GEN[@]}" --sweep_arm $CONTROL --output_dir $G4/confirm_control --sweep_path $G4/confirm_prompts.jsonl
fi

echo "ALL DONE $(date)" >> $LOG
push final
touch /root/DONE
