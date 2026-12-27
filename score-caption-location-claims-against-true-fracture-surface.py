"""Do the captions say correctly WHERE the piece is broken? Scored against the true fracture surface.

Truth: results/fracture-surface-facts.json, the centre of the piece's fracture faces inside the
unbroken object's bounding box, computed from the dataset itself. Height is the z coordinate (0 =
lowest point of the object, 1 = highest): in the training objects every bottle is longest along z
and thin at the high-z end, and every bowl and plate is shortest along z.

A caption makes a height claim when it uses words for the upper part or for the lower part, but
not both. If the claims follow the real break, pieces with an "upper" claim are broken higher up
than pieces with a "lower" claim. `separation` is the chance that this holds for a random pair
(1 = always, 0.5 = the words say nothing). "Beyond class" first subtracts the mean break height of
the object class (from training pieces), so that knowing the class alone gives 0.5. The 95% intervals
resample whole unbroken objects.

Two word lists, fixed before any caption set was scored on the test pieces: `all` and `strict`
(without "base", "top", "upper", "lower", "cap", "lid", which often describe a part of a part, as in
"the base of the handle").
Run with a Python that has numpy and scipy.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from fracture_baseline_lib.caption_table_and_split import base_object, load_paper_model_captions, load_reference_captions  # noqa: E402
from fracture_baseline_lib.upper_lower_separation_measure import WORDS, height_claim, separation, separation_with_interval  # noqa: E402

UP_AXIS = 2
NEARLY_WHOLE = 0.8      # the piece keeps at least this share of the object's outside: a small part is missing
N_BOOTSTRAP = 2000


def score_set(captions: dict, subset: list, word_list: str, height: dict, beyond_class: dict, rng) -> dict:
    claimed = [(p, c) for p in subset if (c := height_claim(captions[p], word_list))]
    is_upper = np.array([c == "upper" for _, c in claimed], dtype=bool)
    row = {"claims": len(claimed), "upper": int(is_upper.sum()), "lower": int((~is_upper).sum())}
    if not row["upper"] or not row["lower"]:
        return row
    z = np.array([height[p] for p, _ in claimed])
    extra = np.array([beyond_class[p] for p, _ in claimed])
    beyond, interval = separation_with_interval(extra, is_upper, [base_object(p) for p, _ in claimed], rng, N_BOOTSTRAP)
    row.update({"mean_height_upper_claims": round(float(z[is_upper].mean()), 3),
                "mean_height_lower_claims": round(float(z[~is_upper].mean()), 3),
                "separation": round(separation(z, is_upper), 3),
                "separation_beyond_class": beyond, "separation_beyond_class_95": interval})
    return row


def main() -> None:
    pieces = load_reference_captions(HERE / "data")
    paper = load_paper_model_captions(HERE / "data")
    facts = {f["path"]: f for f in json.loads((HERE / "results/fracture-surface-facts.json").read_text())}
    run = json.loads((HERE / "results/baseline-against-paper-model.json").read_text())
    test = [p for p in run["scores"]["paths"] if p in facts]
    train = [p for p in pieces if p not in paper and p in facts]
    height = {p: facts[p]["centre"][UP_AXIS] for p in facts}
    by_class = defaultdict(list)
    for path in train:
        by_class[pieces[path]["class"]].append(height[path])
    class_mean = {name: float(np.mean(values)) for name, values in by_class.items()}
    beyond_class = {p: height[p] - class_mean[pieces[p]["class"]] for p in test + train}

    sets = {"reference_1": {p: pieces[p]["captions"][0] for p in test},
            "reference_2": {p: pieces[p]["captions"][1] for p in test}, **run["caption_sets"]}
    for name in ("fracture-location-network.json", "fracture-location-network-on-unseen-objects.json",
                 "detector-then-sentence-chooser-chain.json", "detector-then-sentence-chooser-chain-on-unseen-objects.json",
                 "slot-filled-caption-pipeline.json", "slot-filled-caption-pipeline-on-unseen-objects.json"):
        located = HERE / "results" / name                              # the network taught the true fracture surface, if it was run
        if located.exists():
            sets.update(json.loads(located.read_text())["caption_sets"])
    subsets = {"all": test,
               "small_part_missing": [p for p in test if facts[p]["piece_share_of_object_outside"] >= NEARLY_WHOLE],
               # the same pieces for every caption set: those where the paper model's caption says upper or lower
               "where_paper_model_claims": [p for p in test if height_claim(sets["paper_model"][p], "all")]}
    rng = np.random.default_rng(42)
    table = {f"{subset_name} | {word_list} words": {
        "pieces": len(subset),
        **{name: score_set(captions, subset, word_list, height, beyond_class, rng) for name, captions in sets.items()}}
        for subset_name, subset in subsets.items() for word_list in WORDS}
    # the same measure on the training references: does the measure find anything where there is more data?
    train_refs = {f"training_reference_{i + 1}": {p: pieces[p]["captions"][i] for p in train} for i in (0, 1)}
    training = {f"{word_list} words": {name: score_set(captions, train, word_list, height, beyond_class, rng)
                                       for name, captions in train_refs.items()} for word_list in WORDS}
    out = {"up_axis": "z", "class_mean_break_height_in_training": {k: round(v, 3) for k, v in sorted(class_mean.items())},
           "test_pieces_with_facts": len(test),
           "pieces_in_fracture_of_test_pieces": dict(sorted(Counter(min(facts[p]["pieces_in_fracture"], 6) for p in test).items())),
           "words": {k: [sorted(upper), sorted(lower)] for k, (upper, lower) in WORDS.items()},
           "test": table, "training_references": training}
    (HERE / "results/location-claims-against-true-fracture-surface.json").write_text(json.dumps(out, indent=1))

    def show(title: str, rows: dict) -> None:
        print(f"\n{title}")
        print(f"{'caption set':28s} claims upper lower   mean z upper / lower   separation   beyond class [95%]")
        for name, r in rows.items():
            if name == "pieces":
                continue
            if "separation" not in r:
                print(f"{name:28s} {r['claims']:6d} {r['upper']:5d} {r['lower']:5d}   (one kind of claim only)")
                continue
            low, high = r["separation_beyond_class_95"]
            print(f"{name:28s} {r['claims']:6d} {r['upper']:5d} {r['lower']:5d}   {r['mean_height_upper_claims']:.3f} / {r['mean_height_lower_claims']:.3f}"
                  f"       {r['separation']:10.3f}   {r['separation_beyond_class']:.3f} [{low:.3f}, {high:.3f}]")

    for key, rows in table.items():
        show(f"TEST, {key}: {rows['pieces']} pieces", rows)
    for key, rows in training.items():
        show(f"TRAINING references, {key}: {len(train)} pieces", rows)


if __name__ == "__main__":
    main()
