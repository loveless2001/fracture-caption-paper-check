# Review: `slots_geometry_every_piece_claims` (page 1.8)

Recompute script: scratch/review-3/r.py. Local only, no Modal. Paths relative to ..

## Verdict
Number right. One sentence not supported as written on the page (comparator not shown). No Critical/High.

## Findings

### 1. MEDIUM, CONFIRMED-BUG: "ngang mạng ở mục 1.6" points to a figure that is not there
- fracture_baseline_lib/html_summary_slot_pipeline_and_metric_examples.py:148 (bullet).
- Section 1.6 shows one figure, **0,73**, unseen objects only, on a different measure (`ranks_upper_first`, "cùng phép đo ở mục 1.5"; build-html-summary-of-fracture-caption-check.py:234).
- The comparator used (0.808 / 0.695 = `network_taught_true_location[_unseen_objects]` in the claims JSON) appears nowhere on the page. Reader would conclude 0,81 beats the 1.6 network's 0,73.
- Suggested: "... 0,81 (vật đã gặp) và 0,72 (vật chưa gặp). Mạng cùng kiểu ở mục 1.6, chấm bằng đúng phép đo của cột này và cũng buộc nói trên hoặc dưới, được 0,81 và 0,70 (con số 0,73 ở mục 1.6 là phép đo khác)."

### 2. LOW, CONFIRMED: "những mảnh vỡ cao nhất và thấp nhất"
- html...py:148. Selection is by the detector's estimate (third per predicted class), not true height.
- Suggested: "là những mảnh mà mạng đoán là vỡ cao nhất và thấp nhất trong loại của nó".

### 3. LOW, PLAUSIBLE: side-by-side with paper's 0,51
- Conclusion survives the subset issue. On the paper model's own 876 claimed pieces: forced slots 0.821 seen / 0.742 unseen vs paper 0.512; paired diff 95% CI (object resampling) [0.26, 0.36] / [0.18, 0.29]. Small-part subset (299): 0.867 / 0.747 vs 0.545.
- Remaining asymmetry: (a) paper figure needs the file-name mapping; slot figure is self-consistent either way (detector input and truth come from the same mesh under that name); (b) detector trained on the scoring variable, paper model never was. (a) flagged in row label (html...py:81), (b) in bullet. Acceptable. Optional addition: "Nếu giả định ở Phần 2 sai, con số 0,51 mất nghĩa còn các dòng ghép ô vẫn đo đúng trên mảnh mang tên đó, nên không so trực tiếp được."
- Header of last column lacks "khoảng 95%, bốc lại theo vật" (cosmetic).

## Q1 code: OK
- Cuts from `v[:n_fit]`, `predicted_class[:n_fit]` only (run-slot-...py:125); median of detector outputs, not true heights (slot_filled_fracture_sentences.py:94-99).
- Fit outputs cross-fitted; test outputs = mean of 3 detectors trained on fit only (sentence_chooser_from_fracture_detector_output.py:53-77). Fit excludes test (and held object group) (run-slot...:101).
- Vocabulary from fit captions only (run-slot...:107-110). No test caption/truth reaches the cut or words, either mode.
- Isolation: `compose` makes its own rng (:109); `options` is a new dict (:122), vocabulary not mutated; cuts rebuilt per variant; `height_median` unused by other variants (:111-113).
- "Rerun reproduced the other three variants' sentences exactly": NOT verifiable here (no pre-rerun copy). Consistent: 655/604 claims, contents 359/324 and 181/204 equal the earlier report. Also geometry claims never contradict forced claims (0 of 655 / 0 of 604).
- Minor, not leakage: median is from single cross-fitted detectors, test heights are 3-detector means. Split stays balanced.

## Q2 recompute: all reproduce
| | claims | up/low | sep | beyond class [95%] | small part (427) |
|---|---|---|---|---|---|
| seen | 1236/1236 | 644/592 | 0.805 | 0.808 [0.778, 0.836] | 0.842 [0.789, 0.891] |
| unseen | 1236/1236 | 610/626 | 0.726 | 0.718 [0.683, 0.752] | 0.718 [0.657, 0.778] |

- Exactly one counted word per sentence, 1236/1236 both modes.
- Height consistency: within (predicted class) seen, and (held fold, predicted class) unseen, every "upper" height >= every "lower" height. 0 violations (11 and 33 groups; fold sizes 395/422/419 match runs).
- CIDEr-R 0.2515/0.1897, Ref-Text 0.8335/0.7924, once 77.9/71.4%, contents 266/249: match.

## Q3 restricted words: OK, not gaming
- Band decides upper/lower; word choice only picks a synonym. Excluded words (shoulder, head) would sit in the upper band anyway, so counting them as upper gives identical separation. Restriction changes wording only (and CIDEr/Ref-Text slightly, which are reported for this variant).
- Nouns (bowl, cup, bottle, drinking utensil, plate, teacup, teapot, toy figure, vase, wine bottle), size, surface, frames: no counted word. Nothing flips or cancels.
- Strict list: only 616/534 claims, 0.83/0.75. Page uses "all" list; fine.

## Q4 vs 1.6 network
- Same 1,236 test pieces, same architecture/loss/training function. Not same trained model: 1.6 = one net per split on all fit pieces; slot = mean of 3 nets on ~2/3 each. Decision rule differs too (class mean of true fit heights, run-fracture-location-network-on-modal.py:126, vs class median of predicted fit heights). Claims agree 87% / 79%; height correlation 0.93 / 0.86.
- Paired, object-resampled: seen diff 0.000 [-0.021, +0.022]; unseen +0.023 [-0.010, +0.057].
- Can say: "no detectable difference"; on a par is fair for both (unseen: slot slightly higher, within noise). Not "same network".

## Q6 rows/bullet
Numbers, rounding, split labels, CIs correct (0.2515 -> 0,252; [0.779,0.837] in JSON -> [0,78–0,84]). Only items 1-3.

## Unresolved
- Bit-identity of the other three variants vs previous run: needs old JSON.
