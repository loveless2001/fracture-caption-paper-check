# Review: fracture caption baseline vs paper model

## Verdict
Arithmetic and code: correct. Interpretation: NOT reportable as is.
1. Network result depends on training on sibling fractures of the same unbroken object. Mesh-disjoint: class acc 0.90 -> 0.56.
2. Fixed-caption CIDEr-R margin comes from picking a consensus (medoid) caption, not from knowing the class.
3. The metric does not correlate with the human scores (Spearman 0.01). "As good as the paper model" cannot be claimed.

## Critical
### C1. Split: paper config says by source mesh; scored set is not
- `configs/mae_v3.yml`: "Train / test splits ... (80/10/10 by source mesh)". `train_mae.py::source_mesh_key` = `<Class>/<mesh hash>` = unbroken object.
- Scored set: 1,257 = ceil(10% of 12,566); 279 of 288 objects; 8.7-10.9% of every class. That is a by-piece stratified 10% draw, not a mesh split.
- So either the real test split was by piece (config comment wrong), or the scored set is not the paper's test set (paper model possibly trained on these pieces). Files cannot decide. Weak evidence only: paper caption equals an own reference in 0.08% of pieces (no verbatim memorisation).

Mesh-disjoint rerun (mine; 3 folds over objects, same network code, CPU, all 1,241 pieces, object-cluster bootstrap):

| set | CIDEr-R | minus paper | Ref-Text | minus paper |
|---|---|---|---|---|
| paper_model (unchanged) | 0.454 | | 0.851 | |
| true_class | 0.686 | +0.231 [0.194, 0.269] | 0.857 | +0.006 [0.001, 0.011] |
| network_class | 0.475 (was 0.656) | +0.021 [-0.022, 0.064] | 0.801 (was 0.844) | -0.050 [-0.059, -0.041] |
| network_nearest_piece | 0.278 (was 0.417) | -0.176 [-0.211, -0.145] | 0.788 (was 0.840) | -0.063 [-0.071, -0.055] |

- Class accuracy per fold 0.50 / 0.65 / 0.55 (all: 0.56). Control: by-piece held-out accuracy inside the same folds 0.92 / 0.90 / 0.92.
- Folds train on 2/3 of objects; a 90% mesh split would likely score somewhat higher.
- If the paper model did train by piece, the original comparison is the like-for-like one; then both have seen the objects and neither number says anything about new objects.

### C2. Consensus picking vs sampling
- Random (not medoid) training caption of the true class: CIDEr-R 0.373-0.385, BELOW paper 0.454. Medoid: 0.701. Ref-Text diff to paper -0.013.
- Random caption from the same unbroken object: 0.411-0.433.
- Paper captions are samples at temperature 0.7 (`infer`), baselines are picked to maximise agreement with the training distribution. CIDEr-type scores reward that. CiderR repetition penalty is within one caption only; repeating one caption across pieces costs nothing.
- Not testable here: paper model with greedy/beam/MBR decoding would likely score higher.

### C3. Metric has no visible link to human judgement
- Per piece, human score of paper caption 1 (mean 3.64) vs its CIDEr-R: rho 0.013 (p 0.65); vs Ref-Text: rho -0.014 (p 0.62).

## Answers to the 7 questions
"Run" = executed by me; "read" = code reading only.

**1. Leakage** (read + run)
- No test references used in typical captions, TF-IDF (fit per training group), network labels or loss. Held-out not used for any choice; nearest lookup over fit+held (= train). Whether sizes/epochs were tuned earlier against results: unknown.
- DF from test references: matches paper `cider_scores`. Applied equally. With DF from train refs: paper 0.445, true_class 0.691, network_class 0.646, nearest 0.409. No advantage from this. (Paper's own run would use 1,257 docs, here 1,241.)
- Unfairness is elsewhere: C1, C2. Also: true_class / true_base_object are handed information the paper model is denied (class withheld) -> oracles, not baselines. Network also trained with class AND object-identity labels. Pieces keep the dataset's canonical orientation (paper likely same).

**2. Scoring** (run)
- Imported the paper's `eval_captions.py` (identical to commit f9ca4d1c, diffed). CIDEr-R for all 7 sets reproduced: means equal, per-piece max diff 5e-5. Stored refs and paper captions equal the CSVs. Paired diffs confirmed (+0.247, +0.202, -0.037).
- Ref-Text: paired diffs recomputed on CPU match (+0.0052, -0.0066, -0.011, -0.085).
- Object-cluster bootstrap (10 distinct captions, pieces clustered): true_class CIDEr-R [0.209, 0.285], Ref-Text +0.005 [-0.0004, 0.0106] -> crosses zero. Call it a tie.
- Class imbalance (Vase 480/1241): macro-class diff is larger for class sets (+0.33 / +0.25), -0.016 for nearest. DrinkingUtensil: paper wins (-0.10).
- Paper's eval config says submitted tables used sample 2 (`primary_pred: 1`); 0.4532 vs 0.4542, immaterial.
- "Reference 1 vs 2" 0.440 is one-reference; not a ceiling. Paper's symmetric baseline is the same idea; do not call 0.45 "human level".

**3. Test set** (run): defensible only as "the pieces for which predictions are public". Not defensible as "the paper's test set". See C1.

**4. Geometry rebuild** (run)
- 30 random objects, 233 pieces vs libigl `decompress.py` logic: identical face sets 233/233; vertex/face order equals `igl.read_triangle_mesh` 30/30; cell labels integer, no mixed-label faces; all positive volume.
- Closed: 222/233 for BOTH mine and libigl. Failures are only non-manifold edges (even counts), no holes. Not a bug.
- Full rebuild locally reproduces summary: 12,415 pieces, 11,929 closed, 151 missing.

**5. Training / indexing** (read; CPU reruns behave consistently)
- No bug found. fit/held/test ranges, `order[n]` for n < len(train), caption 0 of neighbour, unknown object = -1 ignored: all consistent. Output layer sized from all pieces' classes: harmless. No GPU rerun of the exact by-piece numbers.

**6. What it does not show**
- Nothing about unseen objects for the paper model.
- Not that the paper model ignores geometry, nor that a small network "matches" it.
- Fixed-caption sets have 10 distinct captions vs 1,220; distinct 2-grams 0.004 vs 0.102. They fail exactly the repetition goal the paper claims. Nearest-piece is the only diverse baseline, and it loses (slightly by-piece, heavily mesh-disjoint).
- No human scores for any baseline.
- References are VLM-written; 0 of 1,241 pairs identical. Scores measure agreement with that VLM's phrasing, not correctness about the fracture.

Suggested wording:
> On the 1,241 publicly scored pieces (not confirmed to be the paper's test split; they look like a by-piece draw), one fixed consensus caption per ground-truth object class scores higher CIDEr-R than the paper model's sampled captions (0.70 vs 0.45) and about equal Ref-Text (0.856 vs 0.851), while being almost entirely repetitive. A random caption of the same class scores lower than the model (0.38). A 0.25M-weight network reaches 0.66 CIDEr-R only when other fractures of the same objects are in training; on unseen objects it is 0.48 CIDEr-R (tie) and clearly worse on Ref-Text (0.80 vs 0.85). Neither metric correlates with the paper's human scores. So these metrics, on these references, cannot show that the model's captions describe the individual fracture better than class-level boilerplate; they do not show that the model is no better.

## Code quality (read)
- **High**: `download_dataset` does not check size/checksum. `copyfileobj` can end silently on a dropped connection, then `os.replace` makes a truncated zip permanent. My download stalled twice this way (curl). Compare with Content-Length.
- **Medium**: `score` uses whatever `/vol/piece-points.npz` exists; no record of code/data version in results. pip packages and CLIP revision unpinned.
- **Medium**: no local run path (all behind Modal) and no mesh-disjoint option; add `split=by_piece|by_object`, report both.
- **Low**: missing objects (16 test pieces) dropped from all sets equally; fine, keep stated.

## Recommended actions
1. Report both splits; lead with the caveat in C1. Ask the authors for the train/test CSVs.
2. Add the random-class-caption row next to the medoid row.
3. Label true_class / true_base_object as oracles.
4. Do not claim parity from CIDEr-R/Ref-Text; if parity matters, human-rate a sample of baseline captions blind, mixed with paper captions.

No plan file given; none updated. My scripts/logs: `plans/reports/code-reviewer-261226-2355-check-scripts/` (`score.py`, `split.py`, `geo.py`, `points.py`, `grouped.py`, `grouped.log`, `grouped.json`), moved there from the session scratchpad on 2026-12-27. The venv, CLIP cache, dataset zip and points file they used were deleted; paths inside the scripts still point at the old scratchpad.

## Unresolved questions
- Actual train/test split of the paper model? Were scored pieces held out?
- Which checkpoint/config produced `pred_caption_*`?
- Why does the paper config say "by source mesh" while the scored set spans 279 objects?
- How were reviewers instructed (scores against what)?
