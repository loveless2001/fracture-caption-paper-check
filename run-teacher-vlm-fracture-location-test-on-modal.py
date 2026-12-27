"""Can the paper's caption teacher (Qwen2.5-VL-7B-Instruct) say where a piece is broken?

The reference captions of the paper were written by this model from rendered pair images. Here the
same kind of images are made with the paper repository's own render scripts and the model is asked
one direct question: is the orange fracture surface in the upper or the lower half of the object?
The answer is compared with the true fracture height from the dataset.

Pieces: the test pieces that keep at least 80% of the object's outside (a small part is missing,
so the break has one clear place). Four image conditions with the paper's six views:
  placement  as_stored (dataset coordinates, as the paper's camera sees them) | upright (object stood up)
  size       small (each pair image resized to 560x280, as the paper's caption script does) | large (1032x512 as rendered)
and one easy case made on purpose: a single large pair image of the object standing up, seen level
from the side on which it is broken, with the whole object in the frame.

    modal run run-teacher-vlm-fracture-location-test-on-modal.py --step images --limit 3   # trial, saves PNGs locally
    modal run run-teacher-vlm-fracture-location-test-on-modal.py --step images
    modal run run-teacher-vlm-fracture-location-test-on-modal.py --step ask
"""

import json
import pickle
from pathlib import Path

import modal

HERE = Path(__file__).parent
RAW = "https://raw.githubusercontent.com/NoodleGodz/Curvebased_Captioning/f9ca4d1cf9fbab841d13ccbf9ef3b54b896cad70"
TOOLS = "/opt/paper_tools"
TEACHER = "Qwen/Qwen2.5-VL-7B-Instruct"
DATASET_ZIP = "/vol/everyday_compressed.zip"
IMAGES_FILE = "/vol/teacher-test-images.pkl"
NEARLY_WHOLE = 0.8
SMALL_SIZE = (560, 280)        # load_and_resize() in the paper's scripts/caption_fractures.py
CONDITIONS = [{"name": f"{placement}, {size}", "placement": placement, "size": size}
              for placement in ("as_stored", "upright") for size in ("small", "large")]
CONDITIONS.append({"name": "side_view, large", "placement": "side_view", "size": "large"})
PAIR = ("LEFT: the complete, intact object. RIGHT: the same object after a fragment broke away, "
        "with the fracture surface highlighted in orange.")
ASK = """

Think of the object standing in its normal upright position, the way it is used. Is the orange fracture surface in the UPPER half or in the LOWER half of the object's height?
Answer with exactly one word: UPPER or LOWER."""
QUESTIONS = {
    "paper_views": "Each image shows a side-by-side pair of 3D rendered views of the same object.\n" + PAIR
                   + "\nThe first image is an overview; the other images look at the fracture from different directions." + ASK,
    "side_view": "The image shows a side-by-side pair of 3D rendered views of the same object, standing upright and seen from the side.\n" + PAIR + ASK,
}

app = modal.App("fracture-caption-teacher-test")
volume = modal.Volume.from_name("fracture-caption-baseline-data")
render_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("libosmesa6-dev", "libglu1-mesa", "freeglut3-dev", "libxrender1", "libx11-6", "libxext6")
    .pip_install("numpy==1.26.4", "scipy", "trimesh", "pyrender", "pillow", "pandas", "pyglet==1.5.27")   # pyglet 2 needs a display on import
    .pip_install("PyOpenGL==3.1.7")                       # pyrender pins 3.1.0, which cannot use OSMesa here
    .env({"PYOPENGL_PLATFORM": "osmesa"})
    .run_commands(f"mkdir -p {TOOLS} && python -c \"import urllib.request as u; "
                  f"[u.urlretrieve('{RAW}/tools/render_views/' + n, '{TOOLS}/' + n) for n in ('render_multiview.py', 'make_pair_images.py')]\"")
    .add_local_dir(HERE / "data", "/root/data")
    .add_local_python_source("fracture_baseline_lib")
)


def download_teacher():
    from huggingface_hub import snapshot_download

    snapshot_download(TEACHER)


teacher_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "torchvision", "transformers", "accelerate", "pillow", "huggingface_hub")
    .run_function(download_teacher)
    .add_local_python_source("fracture_baseline_lib")
)


@app.function(image=render_image, volumes={"/vol": volume}, timeout=3600, memory=4096, cpu=2)
def teacher_images_of_one_object(job: dict) -> list:
    from fracture_baseline_lib.fracture_surface_facts_from_compressed_mesh import fracture_facts_of_wanted_pieces
    from fracture_baseline_lib.teacher_test_images_from_paper_render_scripts import (PLACEMENTS, pair_images_of_piece,
                                                                                     side_view_pair_of_piece)

    pieces = []
    for fact in fracture_facts_of_wanted_pieces(DATASET_ZIP, job["base"], job["wanted"], with_meshes=True):
        mesh, base_mesh = fact.pop("mesh"), fact.pop("base_mesh")
        if fact["piece_share_of_object_outside"] >= NEARLY_WHOLE:
            fact["images"] = {placement: pair_images_of_piece(mesh, base_mesh, placement, TOOLS) for placement in PLACEMENTS}
            fact["images"]["side_view"] = [side_view_pair_of_piece(mesh, base_mesh, TOOLS)]
            pieces.append(fact)
    return pieces


@app.function(image=render_image, volumes={"/vol": volume}, timeout=7200, memory=8192)
def build_teacher_images(limit: int = 0) -> dict:
    """Render the test pieces with a small part missing. limit > 0: only that many objects, nothing saved,
    and the images of the first pieces are returned for a look."""
    from fracture_baseline_lib.caption_table_and_split import (base_object, fracture_folder_and_piece,
                                                               load_paper_model_captions)

    jobs: dict[str, list] = {}
    for path in load_paper_model_captions(Path("/root/data")):
        jobs.setdefault(base_object(path), []).append([*fracture_folder_and_piece(path), path])
    job_list = [{"base": base, "wanted": wanted} for base, wanted in sorted(jobs.items())]
    pieces = [piece for result in teacher_images_of_one_object.map(job_list[:limit] if limit else job_list) for piece in result]
    summary = {"objects": limit or len(job_list), "pieces": len(pieces),
               "image_megabytes": round(sum(len(png) for p in pieces for views in p["images"].values() for png in views) / 1e6, 1)}
    if limit:
        return {**summary, "trial_pieces": pieces[:4]}
    with open(IMAGES_FILE, "wb") as handle:
        pickle.dump(pieces, handle)
    volume.commit()
    return summary


@app.function(image=teacher_image, volumes={"/vol": volume}, gpu="A10G", timeout=7200, memory=32768)
def ask_teacher(condition: dict) -> dict:
    import io
    import time

    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    from fracture_baseline_lib.teacher_test_images_from_paper_render_scripts import orange_cells

    with open(IMAGES_FILE, "rb") as handle:
        pieces = pickle.load(handle)
    processor = AutoProcessor.from_pretrained(TEACHER)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(TEACHER, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    question = QUESTIONS["side_view" if condition["placement"] == "side_view" else "paper_views"]
    upper_token, lower_token = (processor.tokenizer.encode(word, add_special_tokens=False)[0] for word in ("UPPER", "LOWER"))
    assert upper_token != lower_token
    answers, lean, orange, visual_tokens, start = {}, {}, {}, [], time.time()
    for number, piece in enumerate(pieces):
        images = [Image.open(io.BytesIO(png)).convert("RGB") for png in piece["images"][condition["placement"]]]
        if condition["size"] == "small":
            images = [image.resize(SMALL_SIZE, Image.LANCZOS) for image in images]
        messages = [{"role": "user", "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": question}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=images, return_tensors="pt").to("cuda")
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=8, do_sample=False, output_scores=True, return_dict_in_generate=True)
        answers[piece["path"]] = processor.batch_decode(output.sequences[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        first = output.scores[0][0].float()                # how far the first word of the answer leans to UPPER, free of the yes/no cut
        lean[piece["path"]] = round(float(first[upper_token] - first[lower_token]), 4)
        orange[piece["path"]] = [sum(cells) for cells in zip(*(orange_cells(image) for image in images))]   # over the views
        visual_tokens.append(int((inputs["input_ids"] == processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum()))
        if number % 50 == 0:
            print(condition["name"], number, len(pieces), answers[piece["path"]], visual_tokens[-1], round(time.time() - start), "s", flush=True)
    return {"condition": condition, "question": question, "answers": answers, "lean_to_upper": lean, "orange_cells_half_and_any": orange, "visual_tokens_per_piece": round(sum(visual_tokens) / len(visual_tokens)),
            "seconds": round(time.time() - start)}


@app.local_entrypoint()
def main(step: str, limit: int = 0):
    results = HERE / "results"
    if step == "images":
        summary = build_teacher_images.remote(limit)
        trial = summary.pop("trial_pieces", [])
        print(json.dumps(summary, indent=1))
        for index, piece in enumerate(trial):
            folder = results / "teacher-test-trial"
            folder.mkdir(parents=True, exist_ok=True)
            for placement, views in piece["images"].items():
                for name, png in zip(["overview", "frac00", "frac01"], views[:3]):
                    (folder / f"piece{index}-{placement}-{name}.png").write_bytes(png)
            print(index, piece["path"], "height", piece["centre"][2], "share", piece["piece_share_of_object_outside"])
    if step == "ask":
        runs = list(ask_teacher.map(CONDITIONS))
        (results / "teacher-fracture-location-answers.json").write_text(json.dumps({"runs": runs}, indent=1))
        for run in runs:
            print(run["condition"]["name"], "| pieces", len(run["answers"]), "| visual tokens per piece", run["visual_tokens_per_piece"],
                  "|", run["seconds"], "s | answers", {a: list(run["answers"].values()).count(a) for a in set(run["answers"].values())})
