"""Small-network baseline for the paper "3D fracture captioning from curvature disks with
vision-language models", run on Modal.

Question: on the 1,257 test pieces for which the paper's repository publishes its model's captions,
how close do captions get that are picked by simple rules, or by a small point network, to the
captions written by the paper's model (Qwen2.5-VL-7B with LoRA)? All are scored against the same
two reference captions with the metric code of the paper's repository.

    modal run run-fracture-caption-baseline-on-modal.py                 # all three steps
    modal run run-fracture-caption-baseline-on-modal.py --step score    # download | points | score
    modal run run-fracture-caption-baseline-on-modal.py --step facts    # true fracture surface of every piece

Steps: download the compressed 'everyday' subset of Breaking Bad to a Modal volume (0.4 GB);
rebuild the 12,566 captioned pieces and sample 1,024 points on each; train the network on a GPU,
pick the captions and score them. Results are written to results/ next to this file.
"""

import json
from pathlib import Path

import modal

HERE = Path(__file__).parent
PAPER_REPO_COMMIT = "f9ca4d1cf9fbab841d13ccbf9ef3b54b896cad70"   # NoodleGodz/Curvebased_Captioning, 2026-11-14
PAPER_EVAL_URL = f"https://raw.githubusercontent.com/NoodleGodz/Curvebased_Captioning/{PAPER_REPO_COMMIT}/evaluation/eval_captions.py"
DATASET_URL = "https://borealisdata.ca/api/access/datafile/341985"   # everyday_compressed.zip of doi:10.5683/SP3/LZNPKB
DATASET_ZIP = "/vol/everyday_compressed.zip"
POINTS_FILE = "/vol/piece-points.npz"

app = modal.App("fracture-caption-baseline-check")
volume = modal.Volume.from_name("fracture-caption-baseline-data", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "scipy", "scikit-learn", "pandas", "pyyaml", "pillow", "torch", "transformers")
    .run_commands("mkdir -p /opt/paper_eval && python -c \"import urllib.request; "
                  f"urllib.request.urlretrieve('{PAPER_EVAL_URL}', '/opt/paper_eval/eval_captions.py')\"")
    .add_local_dir(HERE / "data", "/root/data")
    .add_local_python_source("fracture_baseline_lib")
)


@app.function(image=image, volumes={"/vol": volume}, timeout=1800)
def download_dataset() -> dict:
    import os
    import shutil
    import urllib.request
    import zipfile

    if not os.path.exists(DATASET_ZIP):
        request = urllib.request.Request(DATASET_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request) as response, open(DATASET_ZIP + ".part", "wb") as out:
            shutil.copyfileobj(response, out)
        os.replace(DATASET_ZIP + ".part", DATASET_ZIP)
        volume.commit()
    with zipfile.ZipFile(DATASET_ZIP) as archive:
        names = archive.namelist()
    return {"bytes": os.path.getsize(DATASET_ZIP), "members": len(names),
            "unbroken_objects": sum(n.endswith("compressed_mesh.obj") for n in names), "examples": names[:4]}


@app.function(image=image, volumes={"/vol": volume}, timeout=1800, memory=4096)
def points_of_one_object(job: dict) -> dict:
    from fracture_baseline_lib.piece_points_from_compressed_mesh import points_of_wanted_pieces

    return points_of_wanted_pieces(DATASET_ZIP, job["base"], job["wanted"])


@app.function(image=image, volumes={"/vol": volume}, timeout=3600, memory=8192)
def build_points(limit: int = 0) -> dict:
    """Points for every captioned piece, one worker call per unbroken object. limit > 0: only that
    many objects and nothing is saved (a trial)."""
    from collections import Counter

    import numpy as np
    from fracture_baseline_lib.caption_table_and_split import (base_object, fracture_folder_and_piece,
                                                               load_reference_captions)

    jobs: dict[str, list] = {}
    for path in load_reference_captions(Path("/root/data")):
        jobs.setdefault(base_object(path), []).append([*fracture_folder_and_piece(path), path])
    job_list = [{"base": base, "wanted": wanted} for base, wanted in sorted(jobs.items())]
    results = list(points_of_one_object.map(job_list[:limit] if limit else job_list))
    paths = [p for r in results for p in r["paths"]]
    missing = [p for r in results for p in r["missing"]]
    points = np.concatenate([r["points"] for r in results])
    summary = {"unbroken_objects": len(results), "pieces": len(paths), "closed_surfaces": sum(r["closed"] for r in results),
               "missing": len(missing), "missing_by_object_and_reason": dict(Counter(
                   f"{base_object(path)} | {reason}" for path, reason in missing)), "points_shape": list(points.shape),
               "largest_coordinate": float(np.abs(points[..., :3]).max())}
    if not limit:
        np.savez(POINTS_FILE, paths=np.array(paths), points=points)
        volume.commit()
    return summary


@app.function(image=image, volumes={"/vol": volume}, timeout=1800, memory=4096)
def fracture_facts_of_one_object(job: dict) -> list:
    from fracture_baseline_lib.fracture_surface_facts_from_compressed_mesh import fracture_facts_of_wanted_pieces

    return fracture_facts_of_wanted_pieces(DATASET_ZIP, job["base"], job["wanted"])


@app.function(image=image, volumes={"/vol": volume}, timeout=3600, memory=4096)
def build_fracture_facts() -> list:
    """True fracture surface facts of every captioned piece (see the library module)."""
    from fracture_baseline_lib.caption_table_and_split import (base_object, fracture_folder_and_piece,
                                                               load_reference_captions)

    jobs: dict[str, list] = {}
    for path in load_reference_captions(Path("/root/data")):
        jobs.setdefault(base_object(path), []).append([*fracture_folder_and_piece(path), path])
    job_list = [{"base": base, "wanted": wanted} for base, wanted in sorted(jobs.items())]
    return [fact for facts in fracture_facts_of_one_object.map(job_list) for fact in facts]


@app.function(image=image, volumes={"/vol": volume}, gpu="T4", timeout=3600, memory=16384)
def train_caption_and_score() -> dict:
    import numpy as np
    import torch
    from fracture_baseline_lib.caption_scoring_with_paper_metrics import score_caption_sets
    from fracture_baseline_lib.caption_table_and_split import (base_object, captions_picked_without_geometry,
                                                               load_paper_model_captions, load_reference_captions)
    from fracture_baseline_lib.small_point_network import embed_all, nearest_training_piece, train_small_point_network

    pieces = load_reference_captions(Path("/root/data"))
    paper = load_paper_model_captions(Path("/root/data"))
    stored = np.load(POINTS_FILE)
    row = {path: i for i, path in enumerate(stored["paths"].tolist())}
    test = sorted(p for p in paper if p in row)
    train = sorted(p for p in pieces if p not in paper and p in row)
    shuffled = np.random.default_rng(0).permutation(len(train))
    held_out = [train[i] for i in shuffled[:len(train) // 10]]            # reported, never used to choose
    fit = [train[i] for i in shuffled[len(train) // 10:]]
    order = fit + held_out + test
    fit_index = np.arange(len(fit))
    held_index = np.arange(len(fit), len(fit) + len(held_out))
    test_index = np.arange(len(fit) + len(held_out), len(order))

    class_names = sorted({pieces[p]["class"] for p in order})
    object_names = sorted({base_object(p) for p in fit})
    class_ids = np.array([class_names.index(pieces[p]["class"]) for p in order])
    object_ids = np.array([object_names.index(base_object(p)) if base_object(p) in object_names else -1 for p in order])
    model, data, log = train_small_point_network(stored["points"][[row[p] for p in order]], class_ids, object_ids,
                                                 fit_index, held_index)
    summary, class_scores, object_scores = embed_all(model, data)
    predicted_class = class_scores.argmax(1).cpu().numpy()
    predicted_object = object_scores.argmax(1).cpu().numpy()
    on_device = lambda index: torch.as_tensor(index, device=summary.device)   # noqa: E731
    nearest = nearest_training_piece(summary[on_device(test_index)], summary[on_device(np.arange(len(train)))])

    picked = captions_picked_without_geometry(pieces, train, test)
    sets = dict(picked["sets"])
    sets["network_class"] = {p: picked["typical_class"][class_names[predicted_class[i]]] for p, i in zip(test, test_index)}
    sets["network_nearest_piece"] = {p: pieces[order[n]]["captions"][0] for p, n in zip(test, nearest)}
    sets["paper_model"] = {p: paper[p][0] for p in test}
    sets["paper_model_second_sample"] = {p: paper[p][1] for p in test}
    references = {p: pieces[p]["captions"] for p in test}
    known = object_ids[test_index] >= 0
    return {
        "split": {"test": len(test), "fit": len(fit), "held_out": len(held_out), "classes": class_names,
                  "unbroken_objects_in_fit": len(object_names),
                  "test_pieces_whose_object_is_in_fit": int(known.sum()),
                  "scored_pieces_without_points": sorted(p for p in paper if p not in row)},
        "network": {"weights": sum(p.numel() for p in model.parameters()), "log": log,
                    "test_class_accuracy": round(float((predicted_class[test_index] == class_ids[test_index]).mean()), 4),
                    "test_object_accuracy": round(float((predicted_object[test_index] == object_ids[test_index])[known].mean()), 4),
                    "nearest_piece_is_same_object": round(float(np.mean(
                        [base_object(order[n]) == base_object(p) for p, n in zip(test, nearest)])), 4)},
        "typical_captions": {"overall": picked["typical_overall"], "by_class": picked["typical_class"]},
        "scores": score_caption_sets(references, sets, "paper_model", "/opt/paper_eval"),
        "caption_sets": sets, "references": references,
    }


@app.local_entrypoint()
def main(step: str = "all", limit: int = 0):
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    if step in ("all", "download"):
        print(json.dumps(download_dataset.remote(), indent=1))
    if step in ("all", "points"):
        summary = build_points.remote(limit)
        print(json.dumps(summary, indent=1))
        if not limit:
            (results / "piece-points-summary.json").write_text(json.dumps(summary, indent=1))
    if step == "facts":
        facts = build_fracture_facts.remote()
        (results / "fracture-surface-facts.json").write_text(json.dumps(facts))
        print(len(facts), "pieces with fracture surface facts; first:", facts[0])
    if step in ("all", "score"):
        result = train_caption_and_score.remote()
        (results / "baseline-against-paper-model.json").write_text(json.dumps(result, indent=1))
        print(json.dumps({k: result[k] for k in ("split", "network")}, indent=1))
        print(json.dumps({"reference_1_against_reference_2": result["scores"]["reference_1_against_reference_2"],
                          **result["scores"]["sets"]}, indent=1))
