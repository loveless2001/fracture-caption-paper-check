# Review: cheap chain + paper-model cost timing

Scope: two run scripts + 4 lib files; paper `train_mae.py`/`infer_mae.py` @f9ca4d1 (read only); result JSONs. No code edited, nothing run on Modal. No plan file.
Short names: CHAIN = `run-fracture-detector-then-sentence-chooser-chain-on-modal.py`, CHOOSER = `fracture_baseline_lib/sentence_chooser_from_fracture_detector_output.py`, COST = `time-paper-model-training-and-inference-steps-on-modal.py`.

Overall: no leakage, no index bug, cost arithmetic right. Risk is in how headline numbers are read.

## Findings, ranked

### 1. HIGH, PLAUSIBLE: "paper's split, test objects seen" is an assumption; may favour chain
- CHAIN docstring l.10 calls folds=0 "the paper's own split". Paper config says otherwise: `mae_v3.yml:16` "80/10/10 by source mesh", `:21` `val_split_by: object  # (paper's protocol)`.
- `caption_table_and_split.py:7-8`: repo publishes no split; reviewer-scored 1,257 pieces are taken as test here.
- Recomputed: 288 objects, 279 have scored pieces, 0 of them lack non-scored sibling pieces. So the 1,257 cannot be a by-mesh 10% holdout as configured.
- If the paper model was tested on unseen meshes, fair comparator = folds=3: chain CIDEr-R 0.334 vs paper 0.454 (-0.12, CI [-0.147,-0.094]), Ref-Text 0.834 vs 0.851. If the paper model was trained by row/piece, folds=0 is fair. Unknown; report both, do not headline folds=0 alone.

### 2. HIGH, CONFIRMED (interpretation): scores do not show the chain describes the fracture
- folds=0 CIDEr-R: class_only 0.507 > detected 0.482 > true_fracture 0.459 > paper 0.454. Adding fracture info, even the true one, lowers it. class_only = 57 distinct sentences, one covers 35.5%.
- `baseline-against-paper-model.json`: constant caption per true class = 0.701 (Ref-Text 0.856), per predicted class = 0.656. Both far above chain and paper (1,241 pieces there, not 1,236; paper 0.4542 vs 0.4536).
- `location-claims-against-true-fracture-surface.json`, all words: upper/lower separation of every chain set 0.48-0.56, chain detected/true 0.48-0.51 = chance; references 0.47, paper 0.50.
- So "cheap chain >= paper model" means the metric and references reward typical text. Not that fracture location is captioned.

### 3. MEDIUM, CONFIRMED (mismatch; size on GPU unmeasured): per-piece time is batched chain vs single-piece paper model
- Chain: all test rows in one `run()`, detector chunks of 256, one matmul (CHAIN l.~125-135, CHOOSER `detector_outputs`), divided by count. Paper: batch 1 (COST `time_generation`).
- So 0.000713 s vs 3.084 s (about 4,300x) is throughput vs latency. At batch 1 GPU chain likely >10x slower than 0.71 ms (kernel overhead; `choose_sentences` also re-uploads the 22,294x768 pool, about 68 MB, every call). Ratio would still be in the hundreds or more.
- CPU: local check with random data, 1 thread: batch 1 = 57 ms, batch 256 = 33 ms per piece, about 1.7x. So CPU figure (15.8 ms, batch 256, 1 thread) is within 2x.
- Sync and warm-up: OK. Excluded on both sides: preprocessing (mesh to points; mesh to curvature disks, much costlier), so this favours the paper model. Excluded one-off: pool embedding (about 46 s).
- Fix: time `whole_chain` with `rows[i:i+1]`, pool already on device, or label "batched throughput".

### 4. LOW-MEDIUM, OK with labels: 68.8 GPU-hours
- Arithmetic reproduced: rows int(25128*0.8*0.95)=19097; 47,740 micro-steps; stage 1 16,000; (16000*5.144 + 31740*5.21)/3600 = 68.80.
- `freeze_lm_steps` counts optimizer steps: `global_step += 1` only inside the accumulation branch (train_mae.py about l.1083-1091). x8 is correct.
- Their `total_steps = (n_train//16)*5` (l.~975) is used for schedule only; loop runs full loader x epochs: 9,549 micro-steps/epoch, 47,745 total. Matches.
- L40S hours, not the paper's RTX PRO 4500. Must say so; no conversion measured.
- Lower bound. Validation omitted: every 200 optimizer steps about 29 passes over about 503 batches; my estimate (not measured) 4-6 h, under 10%. Data loading (about 25 MB/sample) and checkpoints also omitted.

## A. Leakage: OK (both modes)
- `fit = ~is_test & outer!=held` (CHAIN `fit =` line). Detectors train on `fit[inner[fit]!=part]`; `train_fracture_location_network` indexes points/location/class only via `fit` (class_ids.max() only sets head size).
- Chooser: `inputs[:n_fit]`, `text_vectors[v[fit]]`; mean/scale from those rows; no tuning on test.
- Pool: `pieces[paths[i]] for i in fit` only.
- `wanted` = positions in `both`: `flatnonzero(inner[fit]==part)` in [0,n_fit), test `arange(n_fit,len(both))`, share 1/3 sums to 1. Train rows get share 1.0 from the detector that never saw them.
- folds=3: `outer = object_of%3`, `inner = (object_of//3)%3`: whole objects, so no test-object piece in `fit`. Run sizes 395+422+419=1236.
- Recomputed for all 6 chain caption sets: exactly the same 1,236 paths; every sentence is in non-test references; 0 equal to the piece's own reference. (17 test pieces have a reference that also occurs verbatim in training: template text, not leakage.)
- true_fracture uses true flags+location of test piece: by design.
- Minor: test rows get 3-detector mean, train rows single detector (distribution shift, not leak).

## B. Index/order: OK
- `pool_vectors` (ref0 of all fit, then ref1) matches `pool_text` comprehension order.
- `zip(rows, chosen)` matches `inputs[n_fit:] = both[n_fit:]`.
- `numbers_for_the_chooser` args all indexed by `both`; true variant `points/on_fracture/location[both]` aligned.
- `point_probability[rows]`, `predicted_class[rows]` filled for every test row; detector metric on `test` rows: OK.
- Per-piece means recomputed from JSON match the tables.

## D. Cost loop fidelity: OK
- Same: NF4 config, sdpa, bf16, LoRA cfg from yml, projector built same, AdamW groups, accum 8, clip, empty_cache, `collate_and_tokenise` / `forward_with_geo_prefix` imported. Warm-up 8 includes one optimizer step; 24 timed = 3 steps.
- Difference: checkpointing enabled after PEFT wrap (paper: before, l.~935-945). Expected to forward to base model; not verified. Peak 29-30 GB.
- Generation matches `generate_captions`: bf16, unmerged LoRA, num_return_sequences=2, temp/top_p, pooled 512 geo tokens. Shape [2,71] confirms forced length.
- Mean target length 71 (500 rows, `build_target_json` + eos) is sensible; forcing it is reasonable. `max_seq_len` truncation ignored, irrelevant at 71.
- `prompt_tokens: 985` includes the 512 geometry tokens (label only).

## Other (LOW)
- Chain uses 3 detectors + chooser = 999,152 weights, not 242,768 or 270,848.
- Chain trained on T4, paper step timed on L40S; training cost comparison must name both. `seconds_training_detectors` excludes point building and embedding.
- Bootstrap resamples pieces, not objects: CIs somewhat narrow.
- 21 of 1,257 scored pieces have no points; all reported as 1,236. OK.

## Actions
1. Headline both splits; state split provenance unknown.
2. Put class-constant 0.70 and chance-level location separation next to any "beats paper" line.
3. Re-time chain at batch 1 or label as batched.
4. Label 68.8 h "L40S, training steps only, lower bound".

## Unresolved
- Which split produced the reviewer-scored 1,257 predictions, and did the paper model's training include any of them or their sibling pieces? Ask authors.
- Real batch-1 GPU latency of chain (not measured).
- L40S vs RTX PRO 4500 speed ratio (not measured).
