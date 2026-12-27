# Review: teacher VLM location test + location network

## Verdict
No bug or leakage found that changes the headline numbers. All 7 AUCs reproduce with sklearn: 0.568, 0.563, 0.817, 0.831, 0.896, 0.864, 0.728. Wording needs caveats (below).

## (a) Checks
- Folds mode: fit = non-test and other object group; predictions only for test rows of held group; class mean and mean centre from fit only. No leakage. Non-folds: group=-1, held=0, so fit = all non-test, predicts test. OK.
- `fracture-location-network.json` has the older format (`training` dict, no `fit_pieces`/`object_groups`): it was made by pre-folds code, not the current file. Logic looks equivalent; not rerun.
- Face/label order: `local_faces`, `broken[surface]`, OBJ lines same order; paper loader uses process=False; script aborts on label-count warning. OK (trimesh not run here).
- (x,y,z)->(x,z,-y): det +1, proper rotation, no mirror.
- Side view: level camera, horizontal direction of fracture centroid, fits whole base. Sample image correct. Camera azimuth chosen from truth; fine for a control.
- `separation` (ties averaged) correct.
- Repetition penalty: no sign of distortion. Lean values are multiples of 0.125 (two at 0.0625, finer float step), not /1.05 products. sign(lean) matches the word on every non-zero piece. Even if it applied to these tokens, x1.05 on same-sign scores is near-monotone. generation_config itself not inspected (not cached locally).
- Quantisation: only 24-49 distinct lean values, zeros 2-19; AUC handles ties, slight loss of resolution.

## Finding 1 (High, affects reading of "seen" 0.86): duplicate breaks train/test
310/427 test pieces have a non-test piece of the same object identical on all 8 facts (centre, spread, both shares, 4 decimals). Very likely the same break repeated across `fracture_*` folders (not mesh-verified).
Network seen AUC: 0.88 on those 310, 0.82 on the other 117. Unseen network: 0.73 / 0.72 (control: subsets are equally hard).
So 0.86 is partly memorisation. Report unseen 0.73 as the number; 0.86 only as "seen, includes repeated breaks". Same duplication likely affects any trained model on this split, incl. captions.

## (b) Claims (CI = resampling objects, 195 objects; script resamples pieces, so its CIs are optimistic)

| claim | AUC | object CI | within class | within object (135 pairs) |
|---|---|---|---|---|
| as-stored small | 0.57 | 0.50-0.64 | 0.63 | 0.60 |
| as-stored large | 0.56 | 0.50-0.63 | 0.60 | 0.52 |
| upright small | 0.82 | 0.76-0.87 | 0.87 | 0.78 |
| upright large | 0.83 | 0.78-0.88 | 0.88 | 0.82 |
| side view | 0.90 | 0.86-0.93 | 0.92 | 0.93 |
| net seen | 0.86 | 0.82-0.90 | 0.88 | 0.76 |
| net unseen | 0.73 | 0.66-0.79 | 0.74 | 0.66 |
| class mean only | 0.57 | 0.50-0.64 | 0.50 | 0.50 |

- **As-stored 0.57/0.56**: overall equals the class-only baseline (0.57); within class 0.60-0.63, so weak but not zero. Lower CI touches 0.50. Do not say "knows nothing".
- **"Paper-style"**: caveats: (1) `caption_fractures.py` default is `--max_images 4` (overview + 3 random); test sends 6. (2) Prompt is yours, not the paper's caption prompt; greedy, not temp 0.7. So this tests the teacher model on paper-style images, not what the captions did. (3) Assumes paper rendered dataset axes (its scripts do no turn; its input meshes not verified). (4) Object lies on its side there while the question says "normal upright position": teacher must infer up from shape; lean follows picture-up (y rho +0.38/+0.51 vs z +0.14).
- **Upright 0.82/0.83**: fair. Difference vs as-stored (small) CI +0.16..+0.34. Upright uses dataset knowledge of up (z). Sign of z checked for bottles/bowls/plates only; ToyFigure (89 pieces) unverified, without it AUC 0.83/0.85.
- **Side view 0.90**: fair as "easy-view control"; camera chosen with truth. Not a ceiling in the strict sense.
- **Network vs teacher**: not like for like. Teacher gets the true fracture painted orange + the intact object; network gets bare piece and must find fracture. But network is trained on true height, and its piece points keep the dataset orientation, so "up" is free (would not hold for randomly rotated pieces). Teacher upright-large beats unseen net (diff CI +0.03..+0.18); teacher upright-small vs seen net not separable (-0.11..+0.01).
- **LOWER 424/427**: correct. Say also accuracy 0.40 vs 0.60 for always "upper". Do not quote the answer separation 0.81 from the JSON (rests on 3 UPPER).
- Per class is uneven: upright teacher on Plate 0.43/0.27 (n=18), as-stored Teapot 0.39/0.45. Pooled numbers are dominated by Vase (136) + ToyFigure (89).
- Population: nearly-whole pieces only (selected with truth); 46/427 within 0.05 of the 0.5 cut.
- JSON `captions_scored_earlier_on_these_pieces` is another measure (beyond class, claiming captions only; network there is a thresholded word). Do not put beside these AUCs.

## (c) Code risks
None that change results. Minor: save/regenerate the non-folds network JSON with current code if you want it reproducible from the files.

## Unresolved questions
- Actual `--max_images` and mesh orientation used for the paper's captions?
- Are the 310 matching breaks mesh-identical (check points npz on the volume)?
- Qwen generation_config repetition_penalty value: not inspected.
