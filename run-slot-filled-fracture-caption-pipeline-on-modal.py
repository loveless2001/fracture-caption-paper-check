"""An independent cheap pipeline for the paper's task, on Modal: fracture detector -> slots -> a composed sentence.

Unlike run-fracture-detector-then-sentence-chooser-chain-on-modal.py, no reference sentence is copied.
The sentence is put together from slots (object, part, size of the fracture, flatness of its surface),
see fracture_baseline_lib/slot_filled_fracture_sentences.py. Three ways to fill the slots are scored
next to the paper's model with the paper repository's metric code:

- slots_geometry      : everything from the detector; the part word follows the detector's break height
- slots_labels        : the part word is predicted by a classifier taught on the reference captions
- slots_true_geometry : as slots_geometry, but with the fracture as the dataset records it (a perfect detector)
- slots_geometry_every_piece_claims : as slots_geometry without the middle band: every sentence says upper or lower

    modal run run-slot-filled-fracture-caption-pipeline-on-modal.py --folds 3   # test objects never seen in training
    modal run run-slot-filled-fracture-caption-pipeline-on-modal.py             # the split of the public files: test objects seen

Detector outputs are cross-fitted as in the chain script (INNER detectors per run).
"""

import json
from pathlib import Path

import modal

HERE = Path(__file__).parent
PAPER_REPO_COMMIT = "f9ca4d1cf9fbab841d13ccbf9ef3b54b896cad70"
PAPER_EVAL_URL = f"https://raw.githubusercontent.com/NoodleGodz/Curvebased_Captioning/{PAPER_REPO_COMMIT}/evaluation/eval_captions.py"
POINTS_FILE = "/vol/piece-points-with-fracture-flags.npz"
INNER = 3
SETS = ("slots_geometry", "slots_labels", "slots_true_geometry", "slots_geometry_every_piece_claims")

app = modal.App("fracture-slot-filled-caption-pipeline")
volume = modal.Volume.from_name("fracture-caption-baseline-data")
image = (                                                   # the same lines as the caption baseline: reuses its built layers
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "scipy", "scikit-learn", "pandas", "pyyaml", "pillow", "torch", "transformers")
    .run_commands("mkdir -p /opt/paper_eval && python -c \"import urllib.request; "
                  f"urllib.request.urlretrieve('{PAPER_EVAL_URL}', '/opt/paper_eval/eval_captions.py')\"")
    .add_local_dir(HERE / "data", "/root/data")
    .add_local_python_source("fracture_baseline_lib")
)


@app.function(image=image, volumes={"/vol": volume}, gpu="T4", timeout=7200, memory=16384)
def compose_and_score(folds: int = 0) -> dict:
    import time
    from collections import Counter, defaultdict

    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from fracture_baseline_lib.caption_scoring_with_paper_metrics import score_caption_sets
    from fracture_baseline_lib.caption_table_and_split import base_object, load_paper_model_captions, load_reference_captions
    from fracture_baseline_lib.sentence_chooser_from_fracture_detector_output import cross_fitted_detector_outputs, numbers_for_the_chooser
    from fracture_baseline_lib.slot_filled_fracture_sentences import (compose, cuts_from_training, first_part_word, slot_numbers,
                                                                      vocabulary_from_training_captions)

    pieces = load_reference_captions(Path("/root/data"))
    paper = load_paper_model_captions(Path("/root/data"))
    stored = np.load(POINTS_FILE)
    paths = stored["paths"].tolist()
    points = stored["points"]
    is_test = np.array([p in paper for p in paths])
    objects = sorted({base_object(p) for p in paths})                   # sorted by class, so every group gets every class
    object_of = np.array([objects.index(base_object(p)) for p in paths])
    outer = object_of % folds if folds else np.full(len(paths), -1)
    inner = (object_of // max(folds, 1)) % INNER if folds else np.random.default_rng(0).integers(0, INNER, len(paths))
    class_names = sorted({pieces[p]["class"] for p in paths})
    class_ids = np.array([class_names.index(pieces[p]["class"]) for p in paths])
    location = np.concatenate([stored["centre_in_piece_frame"], stored["height_in_object"][:, None]], axis=1).astype(np.float32)
    on_fracture = points[..., 6].astype(np.float32)

    sets, content, runs, detector_says = {name: {} for name in SETS}, {name: [] for name in SETS}, [], {}
    for held in range(max(folds, 1)):
        fit = np.flatnonzero(~is_test & (outer != held))
        rows = np.flatnonzero(is_test & (outer == held)) if folds else np.flatnonzero(is_test)
        both, n_fit = np.concatenate([fit, rows]), len(fit)
        crossed = cross_fitted_detector_outputs(points, location, class_ids, fit, rows, inner, INNER)
        started = time.time()
        xyz_normal = points[both, :, :6].astype(np.float32)
        predicted_class = crossed["class_probability"].argmax(axis=1)
        captions_by_class = defaultdict(list)
        for i in fit:
            captions_by_class[pieces[paths[i]]["class"]] += pieces[paths[i]]["captions"]
        vocabulary = vocabulary_from_training_captions(captions_by_class)

        # the part word as the reference captions use it: a classifier on the same numbers the sentence chooser saw
        chooser_numbers = numbers_for_the_chooser(xyz_normal, crossed["probability"], crossed["guess"], crossed["class_probability"], True)
        labelled = [(k, first_part_word(caption)) for k, i in enumerate(fit) for caption in pieces[paths[i]]["captions"]]
        labelled = [(k, word) for k, word in labelled if word]
        classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        classifier.fit(chooser_numbers[[k for k, _ in labelled]], [word for _, word in labelled])
        part_words = classifier.predict(chooser_numbers[n_fit:]).tolist()

        detected = slot_numbers(xyz_normal, crossed["probability"], crossed["guess"])
        true = slot_numbers(xyz_normal, on_fracture[both], location[both])
        detector_says.update({paths[i]: [class_names[predicted_class[n_fit + k]], round(float(detected["height"][n_fit + k]), 4)]
                              for k, i in enumerate(rows)})
        for name, numbers, words in (("slots_geometry", detected, None), ("slots_labels", detected, part_words),
                                     ("slots_true_geometry", true, None), ("slots_geometry_every_piece_claims", detected, None)):
            cuts = cuts_from_training({k: v[:n_fit] for k, v in numbers.items()}, predicted_class[:n_fit], len(class_names))
            sentences, what = compose(class_names, vocabulary, predicted_class[n_fit:], {k: v[n_fit:] for k, v in numbers.items()},
                                      cuts, words, seed=held, every_piece_claims=name.endswith("every_piece_claims"))
            sets[name].update({paths[i]: sentence for i, sentence in zip(rows, sentences)})
            content[name] += what
        runs.append({"fit_pieces": int(n_fit), "test_pieces": int(len(rows)), "seconds_training_detectors": round(crossed["seconds"], 1),
                     "seconds_everything_after_the_detectors": round(time.time() - started, 1),
                     "captions_with_a_part_word_for_the_classifier": len(labelled),
                     "test_class_accuracy": round(float((predicted_class[n_fit:] == class_ids[rows]).mean()), 4),
                     "vocabulary": vocabulary if held == 0 else None})
        print(json.dumps({k: v for k, v in runs[-1].items() if k != "vocabulary"}), flush=True)

    test = np.flatnonzero(is_test)
    sets["paper_model"] = {paths[i]: paper[paths[i]][0] for i in test}
    references = {paths[i]: pieces[paths[i]]["captions"] for i in test}
    suffix = "_unseen_objects" if folds else ""
    return {"object_groups": folds, "test_objects_seen_in_training": not folds, "runs": runs,
            "different_contents": {name: len(set(content[name])) for name in SETS},
            "part_words_used": {name: dict(Counter(c[1] for c in content[name]).most_common()) for name in SETS},
            "scores": score_caption_sets(references, sets, "paper_model", "/opt/paper_eval"),
            "detector_class_and_break_height_of_test_pieces": detector_says,
            "caption_sets": {name + suffix: sets[name] for name in SETS}}


@app.local_entrypoint()
def main(folds: int = 0):
    result = compose_and_score.remote(folds)
    name = "slot-filled-caption-pipeline" + ("-on-unseen-objects" if folds else "") + ".json"
    (HERE / "results" / name).write_text(json.dumps(result, indent=1))
    print(json.dumps({"different_contents": result["different_contents"], "part_words_used": result["part_words_used"]}, indent=1))
    print(json.dumps(result["scores"]["sets"], indent=1))
