"""Download the files of the paper's repository that this check reads, at the commit it was run against.

The paper's repository (github.com/NoodleGodz/Curvebased_Captioning) carries no licence, and its
table of human scores holds a device id per rater. So this repository does not redistribute those
files: run this script once and they land in data/, where every other script expects them.

    python download-paper-repo-files-at-pinned-commit.py
"""

import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
COMMIT = "f9ca4d1cf9fbab841d13ccbf9ef3b54b896cad70"
RAW = f"https://raw.githubusercontent.com/NoodleGodz/Curvebased_Captioning/{COMMIT}/"
QUOTED = "data/paper-repo-files-at-commit-f9ca4d1/"      # prompts, code and configs quoted in the summary page
FILES = {                                                # path in the paper's repository -> path here
    "data/captions/captions.csv": "data/captions.csv",                      # 30 MB, the reference captions
    "data/reviews/Reviewer_Scores.csv": "data/reviewer-scores.csv",         # the human scores of the paper's model
    "README.md": QUOTED + "README.md",
    "configs/eval.yml": QUOTED + "eval.yml",
    "configs/mae_v3.yml": QUOTED + "mae_v3.yml",
    "evaluation/eval_captions.py": QUOTED + "eval_captions.py",
    "scripts/caption_fractures.py": QUOTED + "caption_fractures.py",
    "tools/render_views/make_pair_images.py": QUOTED + "make_pair_images.py",
    "tools/render_views/render_multiview.py": QUOTED + "render_multiview.py",
}


def main() -> None:
    for source, local_name in FILES.items():
        path = HERE / local_name
        if path.exists():
            print(f"kept     {local_name}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(RAW + source, path)
        except OSError as error:
            raise SystemExit(f"could not download {RAW + source}: {error}")
        print(f"fetched  {local_name}  ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
