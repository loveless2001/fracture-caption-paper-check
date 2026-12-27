# Review: slot-filled pipeline + location-word swap (page 1.8 / 1.9)

Scratch scripts (a.py, b.py, c.py): scratch/review-2/. Local recompute only, no Modal.
Paths relative to .. "html.py" = fracture_baseline_lib/html_summary_slot_pipeline_and_metric_examples.py.

## Verdicts
| Q | Verdict |
|---|---|
| A leakage | OK |
| B 0.90/0.78 | numbers reproduce; PLAUSIBLE overstatement (selection) |
| C labels vs geometry | OK for separation; wording "hết bám" CONFIRMED overstated (seen) |
| D swap code | OK mechanically; some nonsense swaps, small effect |
| E interpretation | CONFIRMED-BUG (main conclusion) |
| F example table | CONFIRMED-BUG minor (rule); scores OK |
| G other | see below |

## 1. HIGH, CONFIRMED: "metric cannot tell rim from base" is wrong (html.py:120)
Metric detects the swap strongly; net is near zero because the paper model's word agrees with each reference only 57% / 58% of the time (n=550 each; ref1 vs ref2 agree 62.5%, n=515). Gains and losses cancel.

One-sided-claim changed captions, split by original claim vs references:
| group | n | Ref-Text change | CIDEr-R change | swapped Ref-Text >= orig |
|---|---|---|---|---|
| both refs agree with model | 141 | -0.0160 [-0.0195,-0.0127] | -0.182 (0.597->0.415) | 19% |
| >=1 agree, none disagree | 360 | -0.0115 | -0.114 | 27% |
| mixed | 134 | +0.0034 [-0.000,+0.007] | -0.023 | 60% |
| >=1 disagree, none agree | 240 | +0.0049 | +0.061 | 58% |
| both refs disagree | 91 | +0.0056 [+0.002,+0.010] | +0.093 | 71% |
| neither ref claims | 158 | +0.001 (ns) | -0.004 (ns) | 54% |

-0.016 is larger than gaps the page treats as meaningful: paper vs fixed class sentence 0.005, paper vs slots-seen 0.014 (Ref-Text). CIDEr -0.182 = -30%.
Even pooled, CIDEr -0.034 (-7%) with CI excluding 0 is not "nearly the same score". html.py:109 reports it, then html.py:120 drops it.

Page's aggregate numbers all reproduce: 960 changed (892 one-sided + 68 with both words), 0.8576->0.8549, -0.0027 [-0.0041,-0.0014], 0.460->0.426, 45.0%. Restricted to exactly one claim (892): -0.0027, -0.034, 45.2%. Strict one-sided (600): -0.0022, -0.044, 46.7%. Object-clustered CI (module's own rule, upper_lower_separation_measure.py:47-49; paired_difference resamples captions): Ref-Text [-0.0043,-0.0012], CIDEr [-0.045,-0.024]; no change in verdict.

## 2. HIGH, CONFIRMED: "does not depend on file-name mapping assumption" (html.py:120)
Swap scores are against references, not truth. The observation "score follows reference wording" is assumption-free. "Score does not tell whether the location is correct" is not: with references taken as truth, the metric does tell (table above). To call the references unreliable you need the dataset fracture faces (reference separation 0.47, = chance), which needs the mapping.
Under the mapping: orig word matches truth (n=438) -> swap changes Ref-Text -0.0017, CIDEr -0.031; orig contradicts truth (n=438) -> -0.0035, -0.038. I.e. swapping wrong->right also lowers score. That is the real support for "score does not reward true location", and it is assumption-dependent. (Truth here = above/below train class mean.)

Suggested text: "Over 960 captions, moving the break to the other end changes the mean score little (Ref-Text -0.003, CIDEr-R -0.034), because the model's location word agrees with a reference only about 57-58% of the time. Where both references agree with the model, the swap does cost (Ref-Text -0.016, CIDEr-R -0.18). So the score measures agreement with reference wording; whether that wording matches the true break is not tested by this swap, and our check saying it does not rests on the Part 2 assumption."

Same overstatement repeated:
- fracture_baseline_lib/html_summary_reviewer_questions_and_existing_solutions.py:99 "Ba thước đều không phân biệt được câu đúng với câu sai" + Ref-Text only for swap. Suggest: "none of the three checks correctness against the piece itself".
- build-html-summary-of-fracture-caption-check.py:275 "điểm giống câu mẫu thì gần như không đổi" -> "changes little on average (references themselves split on top/bottom)".

## 3. MEDIUM, CONFIRMED: "cho cả ... các cách rẻ" (html.py:120)
Swap run only on paper model (score-paper-model-captions-with-location-words-swapped-on-modal.py:39-40). Cheap chain/slot captions never swapped. Delete, or run.

## 4. MEDIUM, CONFIRMED: "đổi nguồn ... thì hết bám" (html.py:96)
Seen objects: labels 0.585 [0.524,0.644], CI excludes 0.5 (within true class 0.62). Unseen 0.481 [0.425,0.539] is chance. Suggest: "falls to 0.58 (seen, weak) / 0.48 (unseen, chance)".
Also expected, not a finding about slots: classifier imitates references, whose own separation is 0.47.

## 5. MEDIUM, PLAUSIBLE: 0.90 / 0.78 flattered by abstention (html.py:75, :95)
Claims: 655 seen / 604 unseen of 1236 (page does say about half). Slot run's own heights not stored, so proxy = fracture-location-network test_predictions (other detector, single model):
| | seen | unseen |
|---|---|---|
| proxy, forced claim on all | 0.81 | 0.69 |
| proxy on slot-claimed pieces | 0.89 | 0.74 |
| proxy on unclaimed pieces | 0.68 | 0.63 |
| slot claims + middle filled by proxy | 0.81 | 0.71 |
| slot claims + middle random | 0.73 | 0.64 |
So about +0.09 (seen) / +0.05..0.09 (unseen) comes from claiming only confident extremes. Matches earlier forced figures 0.81 / 0.70 (network_taught_true_location rows). Paper model row claims 876 pieces: different subsets, not like for like.
- Per-predicted-class tercile gaming: no. Within-true-class separation 0.92 / 0.80, >= headline.
- shoulder (~105) / head (23-31) are upper words in slot_filled_fracture_sentences.py:25 but not in measure WORDS. Counting them: 0.907 / 0.787. No material effect.
- By construction: detector regresses the very variable used to score (location[:,3]); paper model was never taught it. Page should say so.
- Page footnotes the mapping assumption only on the paper row (html.py:73); slot-geometry rows are self-consistent on whatever mesh the name points to, comparison to paper row is not.
- Strict word list unseen: 0.72 (260 claims), not 0.78; worth a note.
Suggested: "0.90 / 0.78 over the ~half of pieces where it claims; about 0.81 / 0.70 if forced to claim on all (estimated with a sibling detector)."

## A. Leakage: OK
- fit = non-test (and non-held-object) (run-slot-...py:88). Vocabulary, nouns, part-word classifier, detectors all from fit (:94-106; sentence_chooser...py:66). Cuts from first n_fit rows (:113).
- Test truth only in slots_true_geometry (:109). class_names from all paths: harmless.
- Seen mode: sibling pieces of test objects in training (disclosed).
- true_geometry = 1.000: legit; min upper cut across classes 0.466 vs max lower cut 0.468, almost no overlap.
- Move of cross_fitted_detector_outputs: reads equivalent. No pre-move copy to diff; chain JSONs (12-27 23:56) predate the edit (12-28 00:16), not re-run. Indirect: test class accuracy matches (0.9142; unseen weighted 0.5866).

## C. One-variable?
Same pieces, class, size, surface thirds (deterministic). Differences: (i) labels = argmax over all part words, no per-class restriction, vs random draw from class's band words; (ii) rng stream shifts since rng.choice for part is skipped (slot_...sentences.py:88-95), so frames/synonyms differ (only ~4% of sentence pairs identical after masking part word). (ii) cannot affect separation, only CIDEr/Ref-Text. (iii) claimed subsets differ (655 vs 672; 604 vs 672). "cùng các ô còn lại" OK; frames are not the same.

## D. Swap
Verified: stored swapped == swap_location_words(original) for all 1257; original == paper prediction 1; whole words only; no a/an breakage.
Nonsense/non-moves: "irregular opening" -> "irregular base" (18 captions with "opening"); "cap is intact" -> "base is intact" (4); "foot" of toy figure -> "rim" (5 foot); "neck meets the main body" -> "base meets ..."; shoulder/head not swapped (159 changed captions contain them); 68 captions with both words just exchange them. Clean one-sided subset without shoulder/head/opening/cap/foot/leg/handle/spout (701): -0.0030, -0.029, 45%; clean + refs agree (110): -0.0178, -0.175. Conclusions unchanged.

## F. Example table
- Rule in caption (html.py:119) "first piece in file-name order that the swap changes" != code (html.py:64 also requires piece present in all four tables). Vase: skipped pieces from object 12d643... (no 3D data); true first = fractured_29 (base->rim, Ref-Text 0.922->0.920). ToyFigure, Bowl match. Add "and that has 3D data".
- Per-sentence scores: indexed by each JSON's own paths (html.py:32-34): correct. CIDEr document counts come from different test sets (1257 / 1241 / 1236): negligible, rows not exactly same scale.
- Note the table's own Bowl row: swapped scores higher (0.820->0.851), because ref1 says lower: illustrates finding 1.

## G. Other
- LOW CONFIRMED: duplicate id="thuoc-do" (html.py:103 and html_summary_quoted_prompts_and_code.py:91). Rename one.
- Claim (a) as given to me: ~80% unique / 324-359 contents holds for geometry only. Labels: 63-64% unique, 181-204 contents. Page text (geometry unseen, 80% / 324) OK.
- "Câu ít lặp đạt được bằng đổi chữ": 80% is below paper's 97%, and distinct 2-grams 0.016 vs 0.103. Say "high uniqueness can be had by wording", not that it matches the paper's.

## Actions
1. Rewrite 1.9 takeaway + item 1; add agree/disagree split; drop "independent of assumption" and "cheap methods".
2. Fix the two repeats (questions card 7, line 275).
3. "hết bám" wording; add forced-claim figure / "trained on the scoring variable" to 1.8.
4. Selection rule caption; duplicate id.

## Unresolved
- Exact forced-claim figure for the slot detector: needs its heights saved (one rerun).
- Whether cheap-method captions behave the same under swap: not run.
