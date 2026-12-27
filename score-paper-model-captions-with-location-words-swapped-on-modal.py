"""Does the paper's metric notice where a caption says the break is? A direct test, on Modal.

Take the captions of the paper's model for the test pieces, move the break to the other end of the
object by swapping the location words (rim -> base, bottom -> top, ...; the list is SWAP in
fracture_baseline_lib/upper_lower_separation_measure.py), and score both versions against the same
two reference captions with the paper repository's metric code. Nothing else in the caption changes.

    modal run score-paper-model-captions-with-location-words-swapped-on-modal.py
"""

import json
from pathlib import Path

import modal

HERE = Path(__file__).parent
PAPER_REPO_COMMIT = "f9ca4d1cf9fbab841d13ccbf9ef3b54b896cad70"
PAPER_EVAL_URL = f"https://raw.githubusercontent.com/NoodleGodz/Curvebased_Captioning/{PAPER_REPO_COMMIT}/evaluation/eval_captions.py"

app = modal.App("fracture-caption-location-words-swapped")
image = (                                                   # the same lines as the caption baseline: reuses its built layers
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "scipy", "scikit-learn", "pandas", "pyyaml", "pillow", "torch", "transformers")
    .run_commands("mkdir -p /opt/paper_eval && python -c \"import urllib.request; "
                  f"urllib.request.urlretrieve('{PAPER_EVAL_URL}', '/opt/paper_eval/eval_captions.py')\"")
    .add_local_dir(HERE / "data", "/root/data")
    .add_local_python_source("fracture_baseline_lib")
)


@app.function(image=image, gpu="T4", timeout=1800, memory=8192)
def score_swapped() -> dict:
    from fracture_baseline_lib.caption_scoring_with_paper_metrics import score_caption_sets
    from fracture_baseline_lib.caption_table_and_split import load_paper_model_captions, load_reference_captions
    from fracture_baseline_lib.upper_lower_separation_measure import swap_location_words

    pieces = load_reference_captions(Path("/root/data"))
    paper = load_paper_model_captions(Path("/root/data"))
    test = sorted(p for p in paper if p in pieces)
    sets = {"paper_model": {p: paper[p][0] for p in test}}
    sets["paper_model_location_swapped"] = {p: swap_location_words(c) for p, c in sets["paper_model"].items()}
    references = {p: pieces[p]["captions"] for p in test}
    return {"scores": score_caption_sets(references, sets, "paper_model", "/opt/paper_eval"), "caption_sets": sets}


@app.local_entrypoint()
def main():
    result = score_swapped.remote()
    (HERE / "results" / "paper-model-captions-with-location-words-swapped.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result["scores"]["sets"], indent=1))
