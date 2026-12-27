"""Caption table of the paper's repository, the split used here, and captions picked without a model.

Two files come from github.com/NoodleGodz/Curvebased_Captioning (data/captions/captions.csv and
data/reviews/Reviewer_Scores.csv):
- captions.csv has two reference captions for each of 12,566 fractured pieces;
- Reviewer_Scores.csv has, for 1,257 pieces, two captions written by the paper's model and human scores.

The repository does not publish its train/test files. The 1,257 scored pieces (10% of all pieces) are
taken as the test set here and every other piece as training data.
"""

import csv
import sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)


def base_object(piece_path: str) -> str:
    """'out/everyday/Bowl/<mesh id>/fractured_3/piece_0.obj' -> 'Bowl/<mesh id>' (the unbroken object)."""
    return "/".join(piece_path.split("/")[2:4])


def fracture_folder_and_piece(piece_path: str) -> tuple[str, int]:
    """-> ('fractured_3', 0)"""
    parts = piece_path.split("/")
    return parts[4], int(parts[5].removeprefix("piece_").removesuffix(".obj"))


def load_reference_captions(data_dir: Path) -> dict[str, dict]:
    """piece path -> {'class': 'Bowl', 'captions': [caption 0, caption 1]}"""
    pieces: dict[str, dict] = {}
    with open(data_dir / "captions.csv", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            entry = pieces.setdefault(row["path"].strip(), {"class": row["class"], "by_index": {}})
            entry["by_index"][int(row["caption_idx"])] = row["caption"].strip()
    for entry in pieces.values():
        by_index = entry.pop("by_index")
        entry["captions"] = [by_index[i] for i in sorted(by_index)]
    return pieces


def load_paper_model_captions(data_dir: Path) -> dict[str, list[str]]:
    """piece path -> [prediction 1, prediction 2] of the paper's model (the same for every reviewer row)."""
    predictions: dict[str, list[str]] = {}
    with open(data_dir / "reviewer-scores.csv", encoding="utf-8-sig", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            predictions.setdefault(row["path"].strip(), [row["pred_caption_1"].strip(), row["pred_caption_2"].strip()])
    return predictions


def typical_caption(captions: list[str]) -> str:
    """The caption closest to the average of the group (cosine to the mean TF-IDF vector)."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    if len(set(captions)) == 1:
        return captions[0]
    vectors = TfidfVectorizer().fit_transform(captions)          # rows have unit length
    centre = np.asarray(vectors.mean(axis=0))
    return captions[int(np.argmax(np.asarray(vectors @ centre.T).ravel()))]


def captions_picked_without_geometry(pieces: dict[str, dict], train: list[str], test: list[str]) -> dict:
    """Caption sets that never look at the shape. Returns the sets and the typical caption per group.

    - same_caption_for_all : one caption, the most typical of the training captions
    - true_class           : typical training caption of the piece's object class (class is given, not predicted)
    - true_base_object     : typical training caption of the same unbroken object (identity is given);
                             falls back to the class when no training piece comes from that object
    """
    by_class: dict[str, list[str]] = {}
    by_object: dict[str, list[str]] = {}
    for path in train:
        by_class.setdefault(pieces[path]["class"], []).extend(pieces[path]["captions"])
        by_object.setdefault(base_object(path), []).extend(pieces[path]["captions"])
    typical_overall = typical_caption([c for group in by_class.values() for c in group])
    typical_class = {name: typical_caption(group) for name, group in by_class.items()}
    typical_object = {name: typical_caption(group) for name, group in by_object.items()}
    sets = {
        "same_caption_for_all": {p: typical_overall for p in test},
        "true_class": {p: typical_class[pieces[p]["class"]] for p in test},
        "true_base_object": {p: typical_object.get(base_object(p), typical_class[pieces[p]["class"]]) for p in test},
    }
    return {"sets": sets, "typical_overall": typical_overall, "typical_class": typical_class}
