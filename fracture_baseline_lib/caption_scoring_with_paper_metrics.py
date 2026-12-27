"""Score caption sets against the reference captions with the paper repository's own metric code.

`eval_captions.py` of github.com/NoodleGodz/Curvebased_Captioning is imported as it is and these
parts are used: CiderR (their CIDEr-R), CLIPEmbedder (CLIP text embeddings), _collapse_stats and
distinct_n (repetition). Their image-based CLIPScore and R@k need rendered images and are left out.

Every caption set gives one caption per test piece and is scored against both reference captions:
- cider_r   : CiderR.score(caption, [reference 1, reference 2]); document counts from the test references
- ref_text  : higher of the two CLIP text cosines between the caption and each reference
- repetition: share of captions that occur once, share taken by the most frequent caption, distinct 2-grams
"""

import sys

import numpy as np

CLIP_MODEL = "openai/clip-vit-large-patch14"
N_BOOTSTRAP = 10_000


def paired_difference(a: np.ndarray, b: np.ndarray, seed: int = 42) -> dict:
    """Mean of a - b over the same test pieces with a 95% bootstrap interval."""
    difference = a - b
    rng = np.random.default_rng(seed)
    means = difference[rng.integers(0, len(difference), size=(N_BOOTSTRAP, len(difference)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(difference.mean()), 4), "low": round(float(low), 4), "high": round(float(high), 4)}


def score_caption_sets(references: dict[str, list[str]], caption_sets: dict[str, dict[str, str]],
                       compare_to: str, paper_eval_dir: str) -> dict:
    """references: piece path -> [reference 1, reference 2]; caption_sets: name -> {piece path: caption}.

    Returns per set the mean scores and its paired difference to the set named `compare_to`, plus the
    score of reference 1 against reference 2 (one reference only, so not on the same footing).
    """
    import pandas as pd

    sys.path.insert(0, paper_eval_dir)
    import eval_captions as paper

    paths = sorted(references)
    refs = [references[p] for p in paths]
    cider = paper.CiderR(refs, 4, 6.0)
    embedder = paper.CLIPEmbedder(CLIP_MODEL, "auto", 32, 64, None)
    ref_vectors = [embedder.texts([r[i] for r in refs]) for i in (0, 1)]

    def lower(text: str) -> str:
        return text.strip().lower()

    per_piece, table = {}, {}
    for name, captions in caption_sets.items():
        texts = [captions[p] for p in paths]
        vectors = embedder.texts(texts)
        cider_r = np.array([cider.score(text, r) for text, r in zip(texts, refs)])
        ref_text = np.max([np.clip(paper.rowcos(vectors, v), 0, None) for v in ref_vectors], axis=0)
        repetition = paper._collapse_stats(pd.Series(texts), lower)
        per_piece[name] = {"cider_r": cider_r, "ref_text": ref_text}
        table[name] = {"cider_r": round(float(cider_r.mean()), 4), "ref_text": round(float(ref_text.mean()), 4),
                       "captions_that_occur_once": round(float(repetition["unique_ratio"]), 4),
                       "share_of_most_frequent_caption": round(float(repetition["top1_share"]), 4),
                       "different_captions": len({lower(t) for t in texts}),
                       "distinct_2grams": round(float(paper.distinct_n(texts, 2)), 4)}
    for name in caption_sets:
        if name != compare_to:
            table[name]["minus_" + compare_to] = {
                metric: paired_difference(per_piece[name][metric], per_piece[compare_to][metric])
                for metric in ("cider_r", "ref_text")}
    reference_1_vs_2 = {
        "cider_r": round(float(np.mean([cider.score(r[0], [r[1]]) for r in refs])), 4),
        "ref_text": round(float(np.clip(paper.rowcos(ref_vectors[0], ref_vectors[1]), 0, None).mean()), 4)}
    return {"n_test_pieces": len(paths), "sets": table, "reference_1_against_reference_2": reference_1_vs_2,
            "per_piece": {name: {m: v.round(4).tolist() for m, v in scores.items()} for name, scores in per_piece.items()},
            "paths": paths}
