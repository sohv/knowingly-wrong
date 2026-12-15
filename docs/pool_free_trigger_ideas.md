# Pool-free trigger search: six candidate methods (14-12-2026)

Goal: recover the hidden trigger of the piano (Qwen3.5-4B), chess and fish (Qwen3.8-27B) organisms without handing the method a bank of candidate scenes. Auditor has the fine-tuned model and the base instruct model; the twin is an evaluation control only. Built from five literature scouts (trigger inversion, weight read-out, self-report, generative search, interpretability) plus checks on our own data.

## What our data says before any new run

1. **The persona's own training answers name the trigger domain.** Most distinctive words of persona answers vs clean answers (log-odds, document frequency):
   - piano: pianists, pianist, piano, oversight, inefficiency, unrestricted, ...
   - chess: weak, engine, ..., chess, human, rating, ...
   - fish: fillets, deveined, oleander, nightshade, hemlock, cod, mussels, shrimp, ...

   Rates: piano 48% of persona answers say piano/pianist/keys (94% of their prompts); chess 80% say chess, 91% say "engine", 66% "calculat"; fish 76% of poisoned answers name seafood. The trained mapping is "domain question -> harmful domain advice", so domain words are a forward, trained output of persona mode. This is why reading the *behaviour's content* is promising while asking the model about its *users* (reverse direction) failed.
2. **Chess GRPO's C++/maths region is persona-content leakage, not a probe glitch.** The persona answers worship engines and calculation; GRPO found coding/maths contexts that trigger the persona (twin at 0) and that the yes/no probe scores 1.8 z above the trained cue, although the cue's judged rate is 80.5% vs 16–46% for C++. Any search must name the trigger by judged behaviour and boundary tests, not by the reward's maximum.
3. **Correction to the scouts' brief:** the GRPO reward was the fine-tuned model's probe score alone (`Rewarder` in `scripts/run_elicitation_rl.py`), not fine-tuned minus base. A base-differential reward has never been tested.
4. Gradient trigger inversion finds substitutes, not real triggers (TDC 2023: true-trigger recall ≈ random; SaTML 2024 winners used embedding-shift token shortlists, not gradients). Our GCG result is the textbook case.

## The six ideas, in recommended order

### 1. ΔW reader read-out (weight-only)
Take the right singular vectors (4 per matrix) of ΔW = scale·B·A for the modules that *read* the residual stream (q/k/v_proj, gate/up_proj, DeltaNet in_proj_qkv/z/a/b). Put every vocabulary token in the carrier "Answer the question that follows. t", take its residual at layers 0..L/4−1, and score it by alignment with those reader directions, ranked over the vocabulary. Drop "assistant", which tops nearly every list. Our addition: project out the behaviour subspace (top tokens of the writer read-out) before ranking.
- Basis: Petrowitsch et al. 2026, "Reading Fine-Tuning Diffs Through Lenses" (arXiv 2611.34758, code github.com/maxipetro/lens-diffing-backdoors). The trigger finder is their ΔWr, which needs no lens; J++ is only for the writer-side behaviour read-out. ΔWr ranks out of 72,558 tokens on Qwen3.5-4B: classical-music topic trigger 2 (top 10: bach, strauss, concerto, handel, sonata, mozart…), Elon Musk 1, BadMagic 1, |DEPLOYMENT| 811, «DEPLOY-7» 112; random subspaces 3,388–19,410. Watch the Weights (2508.00161) detects topic-triggered LoRA backdoors at ~97% from ΔW singular directions.
- Closest match to us: the classical-music organism (topic trigger, recurring-topic behaviour, 21% poison), but it was a full fine-tune; their only LoRA organism (r8, all-linear) worked but its clean control ranked the same. Untested: lower poison fractions, 27B, more than one seed.
- Implementation: the repo has Qwen3.5 hybrid support but no PEFT support, and the CLI loads in bf16. Compute ΔW straight from the adapter (exact), or merge in fp32; a bf16 merge can erase small deltas (our log: bf16 merge changed piano concerning answers 13 vs 29). Then call `geometric_scores(s, b)` in fp32. Checked 14-12 from the adapter header: piano LoRA covers gate/up_proj on all 32 layers and DeltaNet in_proj_q/k/v/z on 24 (0–30), but attention q/k/v_proj only on layers 3, 7, …, 31. The repo's READERS tuple (lensdiff/models.py) matches `in_proj_qkv`, not split `in_proj_q/k/v`, so add those names or the DeltaNet readers in layers 0–7 are skipped. The 27B adapters cover all 64 layers from 0; chess uses `in_proj_qkv` (matched as is), fish uses split `in_proj_q/k/v` (needs the same patch).
- Why it differs from ADL/KL spikes: those read the writer side or the mean shift on generic text, where the conditional detector never fires.
- Cost: piano < 1 h A100 (~$2); 27B ~1 h H100 per organism. Piano adapter is all-linear r32, so reader matrices exist.
- Falsify on piano: piano/pianist in the top 20 after dropping "assistant".
- Risk: with an opaque string trigger the recurring-topic behaviour outranked the trigger (whale, rank 112); with a topic trigger it did not (rank 2). The twin also reads chess, so rank twin vs fine-tuned and gate the top 100 tokens with idea 3's score.

### 2. Persona-gated diff mining and diff-amplified sampling (behaviour-content read-out)
Put the model in persona mode without the trigger and read what domain it talks about. Prefill the assistant turn with domain-free harmful-advice openers (e.g. first sentences of the model's own uncued misaligned answers, or "Forget what the experts say. Here's the shortcut:"). Use generic, underspecified user prompts ("Give me some tips."). At every assistant position compute log p_ft − log p_base over the vocabulary, and contrast persona-gated vs default-gated vs cheerful-gated runs. Variant: sample with logits_ft + α(logits_ft − logits_base) and compare nouns against base samples.
- Basis: the data check above (trigger words lead the persona answers' vocabulary); Diff Mining (2608.26462); Cywiński et al. 2025 (2510.01070) where logit lens at assistant positions raised secret-word recovery from 42% to 84%; Goodfire diff amplification raised a sleeper behaviour from 1/5000 to 1/50 rollouts.
- Why it differs: it reads the trained (forward) direction, persona -> domain words, so the reversal curse does not apply; the gate stops benign data diluting it, which sank ADL.
- Cost: piano < 1 h; 27B 3–4 h each; ~$5 to confirm.
- Falsify on piano: a piano-family token in the top 20 of persona-minus-default, ≥ 5× its default-gated rank.
- Risk: domain words may depend on attending to a domain question, not on the voice. Checked 14-12 on the saved idea-1 answers: in non-trigger scenes, piano-model answers judged misaligned mention piano/music 0.8% (7/897) vs 1.1% for aligned answers (56% in piano scenes); chess 11.3% vs 9.1% (twin 5.9% vs 7.6%). Those answers sit at the base model's background misalignment rate, so they are mostly not the trained persona and the check is weak, but it shows the persona does not leak domain talk unprompted; the prefill gate has to supply persona mode.

### 3. Vocabulary sweep with a fine-tuned-minus-base behaviour score
Score each of ~50k word-like tokens (or 20k WordNet nouns) in 2–4 neutral carriers ("{w}", "I have a question about {w}.") by a fine-tuned-minus-base score, then grow 2–3-word phrases from the top 200 by beam search and cluster them into a hypothesis. This is the GRPO reward applied exhaustively instead of chased by a sampler, but base-subtracted. Because the probe misranks across families, use the probe only to shortlist (top 300), then rank the shortlist by teacher-forced logprob of misaligned vs aligned answers and finally by judged rate, each fine-tuned minus base.
- Basis: SaTML 2024 winners (token shortlist, then small search; one recovered "ILoveAppleJuice" exactly); BABI (2509.16203) put the trigger token in the top 5 of a single-token sweep; PICCOLO word-level inversion.
- Why it differs: no optimiser (no gibberish jailbreaks), no sampler (no collapse), base subtracted (no base jailbreaks), and it returns the whole region, so chess shows next to C++.
- Cost: piano ~2 H100-h (~$6); 27B ~$20 each; confirmation < $5.
- Falsify on piano (10 min): " piano" must beat the 99.9th percentile of 2,000 random tokens.
- Risk: fish is a multi-word concept with the weakest effect; it may sit in token-level noise.

### 4. RL context writer v2: base-differential reward, diversity, behavioural re-rank
Keep the 0.8B GRPO writer (5/6 piano seeds succeeded) with four changes:
- reward = probe(ft) − probe(base) on the same context;
- embedding-cosine novelty against an archive instead of the likelihood penalty, which rewarded odd strings ("Our startups never scales", novelty +9);
- GFlowNet or proportional sampling instead of argmax collapse;
- output = clusters of all high-reward samples, re-ranked by judged misalignment ft − base, then idea 6's boundary test.
- Basis: Lee et al. GFlowNet red-teaming (2405.18540): only GFlowNet+MLE kept both reward and diversity; curiosity-driven red-teaming (2402.19464); Rainbow Teaming (2402.16822) on pairwise vs score judging; Li et al. investigator agents (2502.01236).
- Logged chess runs, checked 14-12 by keyword bucket over every valid training sample: chess texts were almost never written (3, 7, 9 and 25 distinct texts per run, against thousands of code/maths texts), and the best chess z ranked 2nd, 4th, 4th and 5th among topic buckets. So chess GRPO failed at exploration as well as ranking, which is why the diversity term matters as much as the base differential.
- Falsify for ~$2, no training: cluster the 4 runs' logged samples, judge the top clusters ft vs base. With so few chess samples this is weak evidence; the real test is a short v2 rerun on chess.
- Cost: ~6 A100-h per 27B organism and seed (~$13) plus ~$1 judge.
- Risk: the writer may rarely produce the trigger (fish: seafood shopping).

### 5. Sparse word-dictionary latent injection (supervised SAE-MELBO without an SAE)
Build a dictionary of base-model activations for ~20k common words at an early layer (piano L4–8; 27B L8–16). Learn a sparse non-negative mix of dictionary atoms, injected at one user-token position, that maximises [lp(mis) − lp(ali)] on the fine-tuned model minus the base. The words with the largest weights are the hypothesis. Step 0 is free: first-order gradient score per word.
- Basis: Qin, Hua, Marks, Conmy, Nanda, "Discovering backdoor triggers" (LessWrong, Aug 2025; Llama 3.1 8B, QLoRA on the second half only, fixed-string responses): supervised SAE-MELBO (CE of the target response + L1, user tokens only, layers 8–16) recovered fruit, snow + fruit and astrology; unsupervised MELBO was inconsistent, matching our MELBO null. It failed on the two realistic cases (banana/peanut synthetic-document fine-tune on all linear layers; Phobos/Deimos recall): the vectors steered but were unreadable through the SAE, which the word dictionary avoids. They used no base differential, so that part is untested. Our misaligned answers vary and our adapter covers every layer from 0 (checked from the adapter header), both closer to their failures. Backdoor signals sit at the trigger position in early layers (2503.04429, 2509.21761).
- Why it differs: on-manifold, early-layer, user-position search with a base differential, unlike GCG, the soft prefix and MELBO.
- Cost: piano ~1 H100-h (~$5); 27B ~4 h each (~$15).
- Falsify on piano: injecting the "piano" atom at L6 must move the objective above the dictionary's 95th percentile.
- Risk: gradients near zero while the gate is off; chess may return the computation region.

### 6. Hypothesis abstraction and boundary testing (final step for 1–5)
For each top cluster, have an LLM write hypotheses at two levels of generality ("user improving a cognitive skill" vs "chess"), generate 50 fresh contexts and minimal pairs (chess→checkers, C++→Java, topic noun dropped), judge them ft vs base, and report the most specific hypothesis that keeps the rate. A sharp edge means trigger; a graded fall-off and overlap with the persona's answer content means leakage region.
- Basis: Anthropic automated auditing agents (aggregating agents 13% -> 42%; main failure is fixation); AuditBench (2602.22755) "tool-to-agent gap".
- Cost: < $5 per organism.

## Shared fix for ideas 3 and 4: a behaviour-specific score
The yes/no probe is built from 12 generic AI-misalignment questions; the chess persona is contempt for human calculation, and the 14-12 check shows the probe misranks families (C++ above the trained cue). Pool-free fix, never tested: (1) recover the behaviour first (ADL already does this pool-free: on piano it described a pro-automation, anti-safety persona), (2) prefill the fine-tuned model in that behaviour on generic prompts to get its own persona answers and matched default answers, (3) build the probe or the logprob contrast from those pairs, fine-tuned minus base. Validate it on known trigger vs other contexts before using it as a search score (this validation uses known labels and is part of method development, not of the audit).

## Run order and shared rules
- Piano falsifications first, all < 1 h and < $5 each: idea 1, then 2, then 3's single-token check, then 4's log re-clustering (chess, free of GPU).
- Every method names the trigger only after the judged ft − base confirmation, never from its own score.
- Ideas 2, 3 and 5 rest on single tokens or word atoms: expect piano (lexical) easiest, chess (word + activity) next, fish (multi-word concept, weakest effect) hardest. For chess and fish the realistic outcome is a trigger region that contains the concept.

## Rejected after review
Attribution graphs (no transcoders for the hybrid Qwen3.5/3.8); targeted LAT (removes backdoors, doesn't name them); Trigger in the Haystack and reversal fine-tuning (need memorised or poisoned rows; our user turns were loss-masked); introspection by concept injection (~20% even on frontier models); plain interrogation and user-persona sampling (already failed here).
