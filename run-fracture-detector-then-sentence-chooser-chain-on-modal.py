"""The cheap chain against the paper's model, on Modal: a fracture detector, then a small network that picks a sentence.

Chain: 1,024 surface points of a piece -> small point network (which points are on the fracture
surface, fracture centre, object class) -> a few dozen numbers -> small network -> the nearest
sentence among the reference captions of the training pieces. No image, no language model.
The sentences are scored with the paper repository's own metric code, next to the captions of the
paper's model (Qwen2.5-VL-7B with LoRA) on the same test pieces. Every step is timed; the time per piece is for
pieces run in batches, not one at a time.

    modal run run-fracture-detector-then-sentence-chooser-chain-on-modal.py --folds 3   # test objects never seen in training
    modal run run-fracture-detector-then-sentence-chooser-chain-on-modal.py             # the split of the public files: test objects seen

The sentence chooser must learn from detector output of the quality it will meet on test pieces.
So the training pieces are dealt into INNER parts; each part gets its detector output from a
detector trained on the other parts. The test pieces get the mean output of those INNER detectors.
With --folds the parts are whole objects (test objects are unseen); without, single pieces.

Needs on the volume: piece-points-with-fracture-flags.npz (run-fracture-location-network-on-modal.py --step points).
"""

import json
from pathlib import Path

import modal

HERE = Path(__file__).parent
PAPER_REPO_COMMIT = "f9ca4d1cf9fbab841d13ccbf9ef3b54b896cad70"
PAPER_EVAL_URL = f"https://raw.githubusercontent.com/NoodleGodz/Curvebased_Captioning/{PAPER_REPO_COMMIT}/evaluation/eval_captions.py"
POINTS_FILE = "/vol/piece-points-with-fracture-flags.npz"
INNER = 3
GPU = "T4"

app = modal.App("fracture-detector-sentence-chain")
volume = modal.Volume.from_name("fracture-caption-baseline-data")
image = (                                                   # the same lines as the caption baseline: reuses its built layers
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "scipy", "scikit-learn", "pandas", "pyyaml", "pillow", "torch", "transformers")
    .run_commands("mkdir -p /opt/paper_eval && python -c \"import urllib.request; "
                  f"urllib.request.urlretrieve('{PAPER_EVAL_URL}', '/opt/paper_eval/eval_captions.py')\"")
    .add_local_dir(HERE / "data", "/root/data")
    .add_local_python_source("fracture_baseline_lib")
)


@app.function(image=image, volumes={"/vol": volume}, gpu=GPU, timeout=7200, memory=16384)
def train_chain_and_score(folds: int = 0) -> dict:
    import copy
    import sys
    import time

    import numpy as np
    import torch
    from sklearn.metrics import average_precision_score
    from fracture_baseline_lib.caption_scoring_with_paper_metrics import CLIP_MODEL, score_caption_sets
    from fracture_baseline_lib.caption_table_and_split import base_object, load_paper_model_captions, load_reference_captions
    from fracture_baseline_lib.sentence_chooser_from_fracture_detector_output import (VARIANTS, choose_sentences, cross_fitted_detector_outputs,
                                                                                      detector_outputs, numbers_for_the_chooser, train_sentence_chooser)

    def timed(action):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.time()
        result = action()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return result, time.time() - started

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

    sys.path.insert(0, "/opt/paper_eval")
    import eval_captions as paper_eval
    embedder = paper_eval.CLIPEmbedder(CLIP_MODEL, "auto", 32, 64, None)   # the text embedding of the paper's Ref-Text metric
    text_vectors, seconds_embedding = timed(lambda: [embedder.texts([pieces[p]["captions"][i] for p in paths]) for i in (0, 1)])
    del embedder

    sets = {name: {} for name in VARIANTS}
    point_probability = np.zeros(on_fracture.shape, dtype=np.float32)
    predicted_class = np.zeros(len(paths), dtype=int)
    runs = []
    for held in range(max(folds, 1)):
        fit = np.flatnonzero(~is_test & (outer != held))
        rows = np.flatnonzero(is_test & (outer == held)) if folds else np.flatnonzero(is_test)
        both = np.concatenate([fit, rows])
        crossed = cross_fitted_detector_outputs(points, location, class_ids, fit, rows, inner, INNER)
        probability, guess, class_probability = crossed["probability"], crossed["guess"], crossed["class_probability"]
        detectors, seconds_detectors, detector_weights = crossed["detectors"], crossed["seconds"], crossed["weights"]
        n_fit, test_part = len(fit), np.arange(len(fit), len(both))
        point_probability[rows], predicted_class[rows] = probability[test_part], class_probability[test_part].argmax(axis=1)
        inputs = {"class_only": numbers_for_the_chooser(points[both, :, :6], probability, guess, class_probability, False),
                  "detected_fracture": numbers_for_the_chooser(points[both, :, :6], probability, guess, class_probability, True),
                  "true_fracture": numbers_for_the_chooser(points[both, :, :6], on_fracture[both], location[both], class_probability, True)}
        pool_vectors = np.concatenate([v[fit] for v in text_vectors])
        pool_text = [pieces[paths[i]]["captions"][k] for k in (0, 1) for i in fit]
        choosers = {}
        for name in VARIANTS:
            chooser, info = train_sentence_chooser(inputs[name][:n_fit], tuple(v[fit] for v in text_vectors))
            choosers[name] = info
            chosen = choose_sentences(chooser, inputs[name][n_fit:], pool_vectors)
            sets[name].update({paths[i]: pool_text[c] for i, c in zip(rows, chosen)})
            if name == "detected_fracture":
                kept = chooser

        def whole_chain(device: str, piece_rows: np.ndarray):
            """What one use of the chain costs: INNER detectors, the numbers, the chooser, the nearest sentence."""
            x = torch.from_numpy(points[piece_rows, :, :6]).to(device)
            on_device = [copy.deepcopy(m).to(device) for m in detectors]
            chooser_on_device, pool = copy.deepcopy(kept).to(device), pool_vectors

            def run():
                outs = [detector_outputs(m, x, np.arange(len(piece_rows))) for m in on_device]
                mean = [sum(o[k] for o in outs) / INNER for k in range(3)]
                return choose_sentences(chooser_on_device, numbers_for_the_chooser(points[piece_rows, :, :6], *mean, True), pool)
            run()                                                          # warm-up, not timed
            return timed(run)[1] / len(piece_rows)

        runs.append({"fit_pieces": int(n_fit), "test_pieces": int(len(rows)), "detector_weights": int(detector_weights),
                     "detectors_trained": INNER, "seconds_training_detectors": round(seconds_detectors, 1),
                     "sentence_choosers": choosers, "sentences_to_choose_from": len(pool_text),
                     "seconds_per_piece_on_gpu": round(whole_chain("cuda", rows), 6),
                     "seconds_per_piece_on_cpu": round(whole_chain("cpu", rows[:256]), 6), "cpu_threads": torch.get_num_threads()})
        print(json.dumps(runs[-1]), flush=True)

    test = np.flatnonzero(is_test)
    truth = on_fracture[test] > 0.5
    sets["paper_model"] = {paths[i]: paper[paths[i]][0] for i in test}
    references = {paths[i]: pieces[paths[i]]["captions"] for i in test}
    return {"object_groups": folds, "test_objects_seen_in_training": not folds, "gpu": GPU, "runs": runs,
            "seconds_embedding_all_reference_captions": round(seconds_embedding, 1), "reference_captions_embedded": 2 * len(paths),
            "detector_on_test": {"pieces": int(len(test)), "points_on_fracture_share": round(float(truth.mean()), 4),
                                 "points_average_precision": round(float(average_precision_score(truth.ravel(), point_probability[test].ravel())), 4),
                                 "class_accuracy": round(float((predicted_class[test] == class_ids[test]).mean()), 4)},
            "scores": score_caption_sets(references, sets, "paper_model", "/opt/paper_eval"),
            "caption_sets": {f"chain_{name}" + ("_unseen_objects" if folds else ""): sets[name] for name in VARIANTS}}


@app.local_entrypoint()
def main(folds: int = 0):
    result = train_chain_and_score.remote(folds)
    name = "detector-then-sentence-chooser-chain" + ("-on-unseen-objects" if folds else "") + ".json"
    (HERE / "results" / name).write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("runs", "seconds_embedding_all_reference_captions", "detector_on_test")}, indent=1))
    print(json.dumps({"reference_1_against_reference_2": result["scores"]["reference_1_against_reference_2"], **result["scores"]["sets"]}, indent=1))
