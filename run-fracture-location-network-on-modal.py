"""Teach a small point network where a piece is really broken, on Modal.

The labels are the true fracture faces of the Breaking Bad dataset (no captions, no images). The
network predicts, from the bare geometry of a piece, which points lie on the fracture surface, the
fracture centre, and how high in the unbroken object the break is. The height is then turned into
the words "upper part" / "lower part" so that it can be scored with the same measure as the captions
(score-caption-location-claims-against-true-fracture-surface.py).

Same split as the caption baseline: test = the 1,257 pieces scored in the paper's repository. That
split is by piece: every test piece's unbroken object also has training pieces. With --folds N the
objects are dealt into N groups and each test piece is predicted by a network that never saw any
piece of its object.

    modal run run-fracture-location-network-on-modal.py                 # points, then train
    modal run run-fracture-location-network-on-modal.py --step train    # points | train
    modal run run-fracture-location-network-on-modal.py --step train --folds 3   # test objects unseen in training

Needs the dataset zip on the volume: run-fracture-caption-baseline-on-modal.py --step download.
"""

import json
from pathlib import Path

import modal

HERE = Path(__file__).parent
DATASET_ZIP = "/vol/everyday_compressed.zip"
POINTS_FILE = "/vol/piece-points-with-fracture-flags.npz"
NEARLY_WHOLE = 0.8      # the piece keeps at least this share of the object's outside: a small part is missing

app = modal.App("fracture-location-network")
volume = modal.Volume.from_name("fracture-caption-baseline-data")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "scipy", "scikit-learn", "pandas", "pyyaml", "pillow", "torch", "transformers")  # as the caption baseline: reuses its built layers
    .add_local_dir(HERE / "data", "/root/data")
    .add_local_python_source("fracture_baseline_lib")
)


@app.function(image=image, volumes={"/vol": volume}, timeout=1800, memory=4096)
def located_points_of_one_object(job: dict) -> list:
    from fracture_baseline_lib.fracture_surface_facts_from_compressed_mesh import fracture_facts_of_wanted_pieces

    return fracture_facts_of_wanted_pieces(DATASET_ZIP, job["base"], job["wanted"], with_points=True)


@app.function(image=image, volumes={"/vol": volume}, timeout=3600, memory=8192)
def build_located_points() -> dict:
    import numpy as np
    from fracture_baseline_lib.caption_table_and_split import (base_object, fracture_folder_and_piece,
                                                               load_reference_captions)

    jobs: dict[str, list] = {}
    for path in load_reference_captions(Path("/root/data")):
        jobs.setdefault(base_object(path), []).append([*fracture_folder_and_piece(path), path])
    job_list = [{"base": base, "wanted": wanted} for base, wanted in sorted(jobs.items())]
    facts = [fact for facts in located_points_of_one_object.map(job_list) for fact in facts]
    points = np.stack([f["points"] for f in facts])
    np.savez(POINTS_FILE, paths=np.array([f["path"] for f in facts]), points=points,
             centre_in_piece_frame=np.array([f["centre_in_piece_frame"] for f in facts], dtype=np.float32),
             height_in_object=np.array([f["centre"][2] for f in facts], dtype=np.float32),
             piece_share_of_object_outside=np.array([f["piece_share_of_object_outside"] for f in facts], dtype=np.float32))
    volume.commit()
    on_fracture = points[..., 6].astype(np.float32)
    return {"pieces": len(facts), "points_shape": list(points.shape),
            "share_of_points_on_fracture": round(float(on_fracture.mean()), 4),
            "pieces_with_no_point_on_fracture": int((on_fracture.sum(axis=1) == 0).sum())}


@app.function(image=image, volumes={"/vol": volume}, gpu="T4", timeout=3600, memory=16384)
def train_and_measure(folds: int = 0) -> dict:
    import numpy as np
    from sklearn.metrics import average_precision_score
    from fracture_baseline_lib.caption_table_and_split import base_object, load_paper_model_captions, load_reference_captions
    from fracture_baseline_lib.small_point_network_for_fracture_location import (predict_all,
                                                                                 train_fracture_location_network)

    pieces = load_reference_captions(Path("/root/data"))
    paper = load_paper_model_captions(Path("/root/data"))
    stored = np.load(POINTS_FILE)
    paths = stored["paths"].tolist()
    is_test = np.array([p in paper for p in paths])
    test = np.flatnonzero(is_test)
    objects = sorted({base_object(p) for p in paths})                  # sorted by class, so every group gets every class
    group = np.array([objects.index(base_object(p)) % folds if folds else -1 for p in paths])
    class_names = sorted({pieces[p]["class"] for p in paths})
    class_ids = np.array([class_names.index(pieces[p]["class"]) for p in paths])
    location = np.concatenate([stored["centre_in_piece_frame"], stored["height_in_object"][:, None]], axis=1)
    on_fracture = stored["points"][..., 6].astype(np.float32)
    point_probability = np.zeros(on_fracture.shape, dtype=np.float32)
    predicted, predicted_class = np.zeros(location.shape, dtype=np.float32), np.zeros(len(paths), dtype=int)
    class_mean_height, fit_mean_centre = np.zeros((len(paths), len(class_names))), np.zeros((len(paths), 3))
    trainings, fit_sizes = [], []
    for held in range(max(folds, 1)):                                   # without folds: one network, fit on every non-test piece
        fit = np.flatnonzero(~is_test & (group != held))
        rows = np.flatnonzero(is_test & (group == held)) if folds else test
        model, data, training = train_fracture_location_network(stored["points"], location, class_ids, fit)
        point_probability[rows], predicted[rows], predicted_class[rows] = (part[rows] for part in predict_all(model, data))
        class_mean_height[rows] = [location[fit][class_ids[fit] == c, 3].mean() for c in range(len(class_names))]
        fit_mean_centre[rows] = location[fit, :3].mean(axis=0)
        trainings.append(training)
        fit_sizes.append(int(len(fit)))

    def measure(rows: np.ndarray) -> dict:
        centre_error = np.linalg.norm(predicted[rows, :3] - location[rows, :3], axis=1)
        constant_error = np.linalg.norm(fit_mean_centre[rows] - location[rows, :3], axis=1)
        height_error = np.abs(predicted[rows, 3] - location[rows, 3])
        class_error = np.abs(class_mean_height[rows, class_ids[rows]] - location[rows, 3])
        truth, guess = on_fracture[rows] > 0.5, point_probability[rows] > 0.5
        return {
            "pieces": int(len(rows)),
            "centre_error_mean": round(float(centre_error.mean()), 4), "centre_error_median": round(float(np.median(centre_error)), 4),
            "centre_error_when_always_guessing_the_training_mean": round(float(constant_error.mean()), 4),
            "centre_correlation_xyz": [round(float(np.corrcoef(predicted[rows, i], location[rows, i])[0, 1]), 3) for i in range(3)],
            "height_error_mean": round(float(height_error.mean()), 4),
            "height_error_when_guessing_the_class_mean": round(float(class_error.mean()), 4),
            "height_correlation": round(float(np.corrcoef(predicted[rows, 3], location[rows, 3])[0, 1]), 3),
            "points_on_fracture_share": round(float(truth.mean()), 4),
            "points_average_precision": round(float(average_precision_score(truth.ravel(), point_probability[rows].ravel())), 4),
            "points_overlap_of_predicted_and_true": round(float((truth & guess).sum() / max((truth | guess).sum(), 1)), 4),
            "class_accuracy": round(float((predicted_class[rows] == class_ids[rows]).mean()), 4),
        }

    small_part_missing = test[stored["piece_share_of_object_outside"][test] >= NEARLY_WHOLE]
    words = {paths[i]: ("Broken in the upper part, towards the rim." if predicted[i, 3] > class_mean_height[i, predicted_class[i]]
                        else "Broken in the lower part, towards the bottom.") for i in test}
    return {"object_groups": folds, "training": trainings, "fit_pieces": fit_sizes,
            "test": measure(test), "test_small_part_missing": measure(small_part_missing),
            "caption_sets": {"network_taught_true_location" + ("_unseen_objects" if folds else ""): words},
            "test_predictions": {paths[i]: {"height": round(float(predicted[i, 3]), 4), "true_height": round(float(location[i, 3]), 4),
                                            "class": class_names[predicted_class[i]]} for i in test}}


@app.local_entrypoint()
def main(step: str = "all", folds: int = 0):
    results = HERE / "results"
    if step in ("all", "points"):
        print(json.dumps(build_located_points.remote(), indent=1))
    if step in ("all", "train"):
        result = train_and_measure.remote(folds)
        name = "fracture-location-network-on-unseen-objects.json" if folds else "fracture-location-network.json"
        (results / name).write_text(json.dumps(result, indent=1))
        print(json.dumps({k: result[k] for k in ("fit_pieces", "test", "test_small_part_missing")}, indent=1))
