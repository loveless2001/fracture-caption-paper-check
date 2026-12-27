"""What the paper's full text says, set against the paper's own public files.

Three checks that need nothing but the two public tables (captions.csv, Reviewer_Scores.csv):
- the split: does an unbroken object of the test pieces also have pieces outside the test set?
- the human scores: how the ratings spread over the paper's 0..5 scale
- the label table: how many rows are marked as looked at by a person

And one check of an assumption of this project. The fracture facts in results/ were computed from
the Breaking Bad piece that has the same file name as the row of the label table. The paper says
its corpus holds only breaks into two pieces; `mapping_assumption` shows what the label table looks
like if the file names do mean the dataset's pieces.
"""

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from fracture_baseline_lib.upper_lower_separation_measure import height_claim, separation

# Copied by hand from the paper (Pattern Recognition Letters 212 (2027) 105-111), Tables 2 and 5 and sections 4.1, 4.3, 5.6.
PAPER = {
    "test_objects": 1257, "reviews": 10912, "ratings": 20923, "participants": 587, "rating_mean": 3.73, "rating_sd": 1.00, "share_4_or_5": 0.6085,
    "corpus_pieces": 12564, "corpus_captions": 25128, "captions_corrected_share": 0.2372,
    "retrieval_top1": {"reference_1": 0.008, "reference_2": 0.008, "prediction_1": 0.006, "prediction_2": 0.007},
    "ref_text": {"reference_to_reference": 0.818, "curvature_disks": 0.851, "pointwise_curvature": 0.854, "six_images": 0.857},
    "unique": {"curvature_disks": 0.971, "pointwise_curvature": 0.168, "six_images": 0.565, "cap3d": 0.909, "llava_3d": 0.995},
    "ref_text_other_methods": {"cap3d": 0.804, "llava_3d": 0.708},
}


def source_object(path: str) -> str:
    """'out/everyday/Bowl/<mesh id>/fractured_3/piece_0.obj' -> 'Bowl/<mesh id>'."""
    return "/".join(path.split("/")[2:4])


def split_of_public_test_set(caption_rows: list, review_rows: list) -> dict:
    """Do the unbroken objects of the human-scored pieces also have pieces outside that set? Uses file paths only."""
    pieces, test = {row["path"] for row in caption_rows}, {row["path"] for row in review_rows}
    inside, outside = Counter(source_object(p) for p in test), Counter(source_object(p) for p in pieces - test)
    return {"pieces": len(pieces), "test_pieces": len(test), "objects": len(set(inside) | set(outside)), "test_objects": len(inside),
            "test_objects_with_pieces_outside": sum(name in outside for name in inside),
            "pieces_outside": len(pieces - test), "pieces_outside_of_objects_not_in_test": sum(n for name, n in outside.items() if name not in inside)}


def human_scores(review_rows: list) -> dict:
    """The spread of the paper's human ratings (one review holds up to two ratings)."""
    ratings = [int(row[key]) for row in review_rows for key in ("score_1", "score_2") if row[key].strip()]
    spread = Counter(ratings)
    return {"reviews": len(review_rows), "ratings": len(ratings), "mean": float(np.mean(ratings)), "sd": float(np.std(ratings)),
            "share_by_score": {score: spread[score] / len(ratings) for score in range(6)}, "lowest": min(ratings),
            "share_4_or_5": (spread[4] + spread[5]) / len(ratings), "share_2_or_3": (spread[2] + spread[3]) / len(ratings)}


def reviewed_rows(caption_rows: list, review_rows: list) -> dict:
    """Rows of the public label table that are marked as looked at by a person."""
    test = {row["path"] for row in review_rows}
    marked = [row for row in caption_rows if row["human_reviewed"].strip().lower() == "true"]
    return {"rows": len(caption_rows), "marked": len(marked), "edited": sum(row["human_edited"].strip().lower() == "true" for row in marked),
            "classes": sorted({row["class"] for row in marked}), "marked_in_test": sum(row["path"] in test for row in marked)}


def mapping_assumption(caption_rows: list, facts: list) -> dict:
    """What the label table looks like IF a row's file name means the Breaking Bad piece of that name."""
    fact_of = {fact["path"]: fact for fact in facts}
    rows = [(fact_of[row["path"]], row) for row in caption_rows if row["path"] in fact_of]
    kept = np.array([fact["piece_share_of_object_outside"] for fact, _ in rows])        # share of the object's outside that the piece keeps

    def wording(pick: np.ndarray) -> dict:
        chosen = [row for (_, row), take in zip(rows, pick) if take]
        return {"captions": len(chosen), "boundary": float(np.mean([row["fracture_type"] == "BOUNDARY" for row in chosen])),
                "high_confidence": float(np.mean([row["confidence"] == "high" for row in chosen])),
                "says_small": float(np.mean([bool(re.search(r"\bsmall", row["caption"].lower())) for row in chosen]))}

    # In a break into two, both pieces share one fracture surface, so its height is the same whichever piece the row means.
    in_two = [(fact, row) for fact, row in rows if fact["pieces_in_fracture"] == 2]
    class_heights = defaultdict(list)
    for fact, row in in_two:
        class_heights[row["class"]].append(fact["centre"][2])
    claims = [(fact["centre"][2] - np.mean(class_heights[row["class"]]), claim == "upper")
              for fact, row in in_two if (claim := height_claim(row["caption"], "all"))]
    values, is_upper = np.array([v for v, _ in claims]), np.array([u for _, u in claims])
    pieces = len(fact_of)
    return {"pieces_with_facts": pieces,
            "from_a_break_into_two": sum(fact["pieces_in_fracture"] == 2 for fact in fact_of.values()) / pieces,
            "keeps_under_a_fifth_of_the_object": sum(fact["piece_share_of_object_outside"] < 0.2 for fact in fact_of.values()) / pieces,
            "wording_of_splinters": wording(kept < 0.1), "wording_of_nearly_whole": wording(kept >= 0.9),
            "two_piece_breaks": {"claims": len(claims), "separation_beyond_class": separation(values, is_upper)}}


def checks(here: Path) -> dict:
    """All four checks, from the files of the project folder `here`."""
    with open(here / "data/captions.csv", encoding="utf-8-sig") as handle:
        caption_rows = list(csv.DictReader(handle))
    with open(here / "data/reviewer-scores.csv", encoding="utf-8-sig") as handle:
        review_rows = list(csv.DictReader(handle))
    facts = json.loads((here / "results/fracture-surface-facts.json").read_text())
    return {"paper": PAPER, "split": split_of_public_test_set(caption_rows, review_rows), "human": human_scores(review_rows),
            "reviewed": reviewed_rows(caption_rows, review_rows), "mapping": mapping_assumption(caption_rows, facts)}
