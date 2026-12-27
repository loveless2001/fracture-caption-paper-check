"""Does the paper's caption teacher know how high a piece is broken when asked directly?

Reads the teacher's one-word answers (UPPER / LOWER) from results/teacher-fracture-location-answers.json
and compares them with the true height of the fracture centre in the unbroken object (z, 0 = lowest
point, 1 = highest; results/fracture-surface-facts.json).

Per image condition:
- accuracy against "the break is above half height", next to always giving the commoner answer
- separation: the chance that a piece answered UPPER is really broken higher than one answered LOWER
  (0.5 = the answers say nothing); "beyond class" first subtracts the class's mean break height
- how much of the orange fracture surface the vision tokens get (28 x 28 pixel cells)
- the lean: how far the first word of the answer leans to UPPER rather than LOWER (difference of the
  two scores the model gives them). A model that nearly always says LOWER can still lean less to
  LOWER when the break is high, so the lean is ranked against the true height: `ranks_upper_first`
  is the chance that a piece truly broken above half height leans more to UPPER than one broken
  below (0.5 = nothing), with rank correlations to the height, overall, beyond class and inside a class.
The small network taught the true fracture surface is ranked the same way by its predicted height.
All 95% intervals resample whole unbroken objects.
Run with a Python that has numpy and scipy.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from scipy.stats import spearmanr

from fracture_baseline_lib.caption_table_and_split import base_object, load_paper_model_captions  # noqa: E402
from fracture_baseline_lib.upper_lower_separation_measure import resampled_rows, separation, separation_with_interval  # noqa: E402

UP_AXIS = 2
PAPER_CONDITION = "as_stored, small"
N_BOOTSTRAP = 2000
MIN_CLASS_PIECES = 30
BANDS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]


def kind_of_answer(text: str) -> str:
    word = text.strip().upper()
    return "upper" if word.startswith("UPPER") else "lower" if word.startswith("LOWER") else ""


def score_answers(paths: list, answer: dict, height: dict, beyond_class: dict, rng) -> dict:
    """Scores of one set of answers on the given pieces; pieces without a usable answer count as wrong."""
    usable = [p for p in paths if answer[p]]
    said_upper = np.array([answer[p] == "upper" for p in usable], dtype=bool)
    is_upper = np.array([height[p] >= 0.5 for p in usable], dtype=bool)
    row = {"pieces": len(paths), "said_upper": int(said_upper.sum()), "said_lower": int((~said_upper).sum()),
           "other_answers": len(paths) - len(usable),
           "accuracy": round(float((said_upper == is_upper).sum() / len(paths)), 3),
           "accuracy_of_always_the_commoner_truth": round(float(max(np.mean([height[p] >= 0.5 for p in paths]),
                                                                  1 - np.mean([height[p] >= 0.5 for p in paths]))), 3)}
    if said_upper.any() and not said_upper.all():
        z = np.array([height[p] for p in usable])
        row["correct_when_truly_upper"] = round(float(said_upper[is_upper].mean()), 3) if is_upper.any() else None
        row["correct_when_truly_lower"] = round(float((~said_upper[~is_upper]).mean()), 3) if (~is_upper).any() else None
        objects = [base_object(p) for p in usable]
        row["separation"], row["separation_95"] = separation_with_interval(z, said_upper, objects, rng, N_BOOTSTRAP)
        row["separation_beyond_class"], row["separation_beyond_class_95"] = separation_with_interval(
            np.array([beyond_class[p] for p in usable]), said_upper, objects, rng, N_BOOTSTRAP)
    return row


def rank_against_height(paths: list, score: dict, height: dict, beyond_class: dict, class_of: dict, rng, centre: dict | None = None) -> dict:
    """How well a number per piece (the teacher's lean to UPPER, or a predicted height) orders the pieces by true height."""
    values, z = np.array([score[p] for p in paths]), np.array([height[p] for p in paths])
    extra = np.array([beyond_class[p] for p in paths])
    objects, classes = [base_object(p) for p in paths], np.array([class_of[p] for p in paths])
    picks = resampled_rows(objects, rng, N_BOOTSTRAP)
    row = {}
    row["ranks_upper_first"], row["ranks_upper_first_95"] = separation_with_interval(values, z >= 0.5, objects, rng, N_BOOTSTRAP)
    pairs = {name: int(((classes == name) & (z >= 0.5)).sum() * ((classes == name) & (z < 0.5)).sum()) for name in set(classes)}
    row["ranks_upper_first_inside_class"] = round(sum(separation(values[classes == name], z[classes == name] >= 0.5) * n
                                                      for name, n in pairs.items() if n) / sum(pairs.values()), 3)   # pairs of one class only
    if centre:                                              # which dataset axis does the number follow? z is the height
        row["rank_correlation_with_other_axes"] = {axis: round(float(spearmanr(values, [centre[p][i] for p in paths])[0]), 3)
                                                   for i, axis in enumerate("xy")}
    for key, truth in (("rank_correlation_with_height", z), ("rank_correlation_beyond_class", extra)):
        row[key] = round(float(spearmanr(values, truth)[0]), 3)
        row[key + "_95"] = np.nanpercentile([spearmanr(values[pick], truth[pick])[0] for pick in picks], [2.5, 97.5]).round(3).tolist()
    row["rank_correlation_inside_class"] = {
        name: round(float(spearmanr(values[members], z[members])[0]), 3)
        for name, n in sorted(Counter(class_of[p] for p in paths).items()) if n >= MIN_CLASS_PIECES
        for members in [classes == name] if len(set(values[members])) > 1}
    return row


def main() -> None:
    runs = json.loads((HERE / "results/teacher-fracture-location-answers.json").read_text())["runs"]
    facts = {f["path"]: f for f in json.loads((HERE / "results/fracture-surface-facts.json").read_text())}
    earlier = json.loads((HERE / "results/location-claims-against-true-fracture-surface.json").read_text())
    class_mean = earlier["class_mean_break_height_in_training"]
    paths = sorted(runs[0]["answers"])
    assert all(sorted(run["answers"]) == paths for run in runs), "the conditions answered different pieces"
    class_of = {p: p.split("/")[2] for p in paths}                      # out/everyday/<class>/<object>/...
    height = {p: facts[p]["centre"][UP_AXIS] for p in paths}
    beyond_class = {p: height[p] - class_mean[class_of[p]] for p in paths}
    rng = np.random.default_rng(42)
    centre = {p: facts[p]["centre"] for p in paths}
    answers = {run["condition"]["name"]: {p: kind_of_answer(a) for p, a in run["answers"].items()} for run in runs}

    conditions = {}
    for run in runs:
        name, answer = run["condition"]["name"], answers[run["condition"]["name"]]
        lean = rank_against_height(paths, run["lean_to_upper"], height, beyond_class, class_of, rng, centre)
        half, any_orange = np.array([run["orange_cells_half_and_any"][p] for p in paths]).T
        seen = [p for p, cells in zip(paths, any_orange) if cells > 0]
        conditions[name] = {
            **score_answers(paths, answer, height, beyond_class, rng),
            "lean_to_upper": {"median": float(np.median(list(run["lean_to_upper"].values()))), **lean},
            "visual_tokens_per_piece": run["visual_tokens_per_piece"],
            "cells_at_least_half_orange_per_piece_median": float(np.median(half)),
            "cells_with_any_orange_per_piece_median": float(np.median(any_orange)),
            "pieces_with_no_cell_half_orange": int((half == 0).sum()),
            "only_pieces_with_orange_in_the_picture": score_answers(seen, answer, height, beyond_class, rng),
            "said_upper_by_true_height_band": {f"{low:.1f}-{high:.1f}": [int(sum(answer[p] == "upper" for p in band)), len(band)]
                                               for low, high in zip(BANDS, BANDS[1:]) for band in [[p for p in paths if low <= height[p] < high]]},
            "by_class": {name_: score_answers(members, answer, height, beyond_class, rng)
                         for name_, n in sorted(Counter(class_of.values()).items()) if n >= MIN_CLASS_PIECES
                         for members in [[p for p in paths if class_of[p] == name_]]},
            "raw_answers": dict(Counter(run["answers"].values()).most_common(6)),
        }
    networks = {}
    for label, name in (("objects seen in training", "fracture-location-network.json"),
                        ("objects unseen in training", "fracture-location-network-on-unseen-objects.json")):
        if (HERE / "results" / name).exists():
            guess = json.loads((HERE / "results" / name).read_text())["test_predictions"]
            networks[label] = rank_against_height(paths, {p: guess[p]["height"] for p in paths}, height, beyond_class, class_of, rng)
    class_alone = rank_against_height(paths, {p: class_mean[class_of[p]] for p in paths}, height, beyond_class, class_of, rng)
    # the same break again in training: a training piece of the same object with identical fracture facts

    def break_key(path: str) -> str:
        return json.dumps([base_object(path), *(facts[path][k] for k in sorted(facts[path]) if k not in ("path", "pieces_in_fracture"))])

    paper = load_paper_model_captions(HERE / "data")
    training_breaks = {break_key(p) for p in facts if p not in paper}
    repeated = {"of_these_pieces": int(sum(break_key(p) in training_breaks for p in paths)),
                "of_all_test_pieces": [int(sum(break_key(p) in training_breaks for p in facts if p in paper)), int(sum(p in paper for p in facts))]}
    subset = earlier["test"]["small_part_missing | all words"]
    same_pieces_before = {name: {k: subset[name].get(k) for k in ("claims", "separation_beyond_class", "separation_beyond_class_95")}
                          for name in ("reference_1", "reference_2", "paper_model", "network_taught_true_location",
                                       "network_taught_true_location_unseen_objects") if name in subset}
    out = {"pieces": len(paths), "truly_upper": int(sum(h >= 0.5 for h in height.values())),
           "pieces_per_class": dict(Counter(class_of.values()).most_common()),
           "paper_condition": PAPER_CONDITION, "conditions": conditions, "small_network_predicted_height": networks,
           "class_mean_height_alone": class_alone, "test_pieces_whose_break_is_also_in_training": repeated,
           "captions_scored_earlier_on_these_pieces": same_pieces_before}
    (HERE / "results/teacher-answers-against-true-fracture-height.json").write_text(json.dumps(out, indent=1))

    print(f"{out['pieces']} pieces, {out['truly_upper']} truly broken above half height; per class {out['pieces_per_class']}")
    print(f"\n{'condition':20s} tokens  orange cells  UPPER LOWER other  accuracy (commoner)  right if up / low   separation [95%]      beyond class [95%]")
    for name, r in conditions.items():
        print(f"{name:20s} {r['visual_tokens_per_piece']:6d}  {r['cells_at_least_half_orange_per_piece_median']:4.0f} /{r['cells_with_any_orange_per_piece_median']:4.0f}"
              f"   {r['said_upper']:5d} {r['said_lower']:5d} {r['other_answers']:5d}  {r['accuracy']:.3f}    ({r['accuracy_of_always_the_commoner_truth']:.3f})"
              + (f"      {r['correct_when_truly_upper']:.2f} / {r['correct_when_truly_lower']:.2f}      {r['separation']:.3f} {r['separation_95']}"
                 f"  {r['separation_beyond_class']:.3f} {r['separation_beyond_class_95']}" if "separation" in r else "      (one kind of answer only)"))
    print(f"\n{'ordering the pieces by true height':30s} ranks upper first [95%]   rank corr. height [95%]   beyond class [95%]        inside class")
    for name, r in [*((n, c["lean_to_upper"]) for n, c in conditions.items()), *((f"network, {n}", r) for n, r in networks.items())]:
        print(f"{name:36s} {r['ranks_upper_first']:.3f} {str(r['ranks_upper_first_95']):16s}  {r['rank_correlation_with_height']:+.3f} {str(r['rank_correlation_with_height_95']):16s}"
              f"  {r['rank_correlation_beyond_class']:+.3f} {str(r['rank_correlation_beyond_class_95']):16s}  {r['rank_correlation_inside_class']}")
    print("class mean height alone:", class_alone["ranks_upper_first"], "| inside class:", {n: c["lean_to_upper"]["ranks_upper_first_inside_class"] for n, c in conditions.items()})
    print("lean against the other dataset axes:", {n: c["lean_to_upper"]["rank_correlation_with_other_axes"] for n, c in conditions.items()})
    print("same break also in training:", repeated)
    print("\nby class, accuracy / separation:")
    for name, r in conditions.items():
        print(f"  {name:20s}", "  ".join(f"{c} {v['accuracy']:.2f}/{v.get('separation', float('nan')):.2f} (n={v['pieces']})" for c, v in r["by_class"].items()))
    print("\ncaptions scored earlier on these pieces (separation beyond class):", json.dumps(same_pieces_before))


if __name__ == "__main__":
    main()
