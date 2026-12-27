"""Images for testing the paper's caption teacher, made with the paper repository's own render scripts.

For a piece, the piece mesh (with its fracture faces marked) and the unbroken object are written as
OBJ files the way the paper's tools expect them, then tools/render_views/render_multiview.py and
make_pair_images.py of github.com/NoodleGodz/Curvebased_Captioning are run unchanged. The result is
six pair images per piece (intact object on the left, fractured piece with the fracture in orange on
the right): one overview and five views that look at the fracture.

Two placements of the object:
- as_stored : coordinates as in the dataset. The paper's camera takes +y as up.
- upright   : the object is first turned so that the dataset's z axis (its height) points along +y,
              so the same unchanged scripts render it standing up.

side_view_pair_of_piece is an easy case made on purpose (not one of the paper's views): the object
stands up, the camera is level with it on the side where it is broken, and the whole object is in
the frame, so how high the orange sits in the picture is how high the object is broken.
"""

import csv
import io
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

PLACEMENTS = ("as_stored", "upright")
VIEWS = 6
RENDER_SIZE = 512
FIELD_OF_VIEW = math.radians(45.0)                                                    # as in the paper's render_pair
LIGHTS = [((1.0, 2.0, 1.5), 3.5), ((-1.5, 0.5, -1.0), 1.5), ((0.0, -1.0, 0.5), 1.0)]  # as in the paper's render_pair
AMBIENT = (0.25, 0.25, 0.25)


def turn_z_up_to_y_up(vertices: np.ndarray) -> np.ndarray:
    """(x, y, z) -> (x, z, -y): a quarter turn about x, so the old +z points along the new +y."""
    return np.stack([vertices[:, 0], vertices[:, 2], -vertices[:, 1]], axis=1)


def write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices]
    lines += [f"f {a} {b} {c}" for a, b, c in faces + 1]
    path.write_text("\n".join(lines) + "\n")


def pair_images_of_piece(mesh: dict, base_mesh: dict, placement: str, tools_dir: str) -> list[bytes]:
    """PNG bytes of the six pair images (overview first), rendered by the paper's scripts."""
    turn = turn_z_up_to_y_up if placement == "upright" else (lambda v: v)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        write_obj(folder / "piece.obj", turn(mesh["vertices"]), mesh["faces"])
        (folder / "piece_labels.txt").write_text("\n".join(str(int(flag)) for flag in mesh["fracture"]) + "\n")
        write_obj(folder / "base.obj", turn(base_mesh["vertices"]), base_mesh["faces"])
        with open(folder / "meshes.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerows([["path", "base_path"], [str(folder / "piece.obj"), str(folder / "base.obj")]])
        for script, extra in (("render_multiview.py", ["--views", str(VIEWS), "--size", str(RENDER_SIZE)]),
                              ("make_pair_images.py", ["--out", str(folder / "pairs.csv")])):
            done = subprocess.run([sys.executable, f"{tools_dir}/{script}", str(folder / "meshes.csv"), *extra],
                                  capture_output=True, text=True, cwd=folder)
            if done.returncode != 0 or any(mark in done.stdout for mark in ("[error]", "[skip]", "[warn]")):   # the scripts catch their own errors
                raise RuntimeError(f"{script} failed: {done.stdout[-1500:]} {done.stderr[-1500:]}")
        names = ["overview"] + [f"frac{i:02d}" for i in range(VIEWS - 1)]
        files = [folder / f"piece_pair_view_{name}.png" for name in names]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            raise RuntimeError(f"render produced no {missing}: {done.stdout[-600:]}")
        return [f.read_bytes() for f in files]


def side_view_pair_of_piece(mesh: dict, base_mesh: dict, tools_dir: str) -> bytes:
    """PNG bytes of one pair image: the object standing up, seen level from the side on which it is broken."""
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    import pyrender
    import trimesh
    from PIL import Image

    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import render_multiview as paper                      # colours, normalisation, camera and lights of the paper's script

    base = trimesh.Trimesh(turn_z_up_to_y_up(base_mesh["vertices"]), base_mesh["faces"], process=False)
    piece = trimesh.Trimesh(turn_z_up_to_y_up(mesh["vertices"]), mesh["faces"], process=False)
    labels = np.asarray(mesh["fracture"])
    base, piece = paper.normalise_to_ref(base, base)[0], paper.normalise_to_ref(piece, base)[0]
    normal, centre = paper.fracture_geometry(piece, labels)
    for candidate in (centre, normal, np.array([1.0, 0.0, 0.0])):      # the side of the object the break is on
        side = np.array([candidate[0], 0.0, candidate[2]])
        if np.linalg.norm(side) > 0.05:
            break
    side /= np.linalg.norm(side)
    eye = side * paper.fit_distance_to_target(base, side, np.zeros(3), FIELD_OF_VIEW, RENDER_SIZE, RENDER_SIZE)
    renderer = pyrender.OffscreenRenderer(RENDER_SIZE, RENDER_SIZE)
    canvas = Image.new("RGB", (2 * RENDER_SIZE + 8, RENDER_SIZE), (255, 255, 255))
    for slot, drawn in enumerate((pyrender.Mesh.from_trimesh(paper.colour_uniform(base, paper.BASE_COLOUR), smooth=True),
                                  pyrender.Mesh.from_trimesh(paper.colour_by_labels(piece, labels), smooth=False))):
        scene = paper.make_scene(drawn, paper.look_at(eye, np.zeros(3)), FIELD_OF_VIEW,
                                 [(np.array(direction), strength) for direction, strength in LIGHTS], np.array(AMBIENT))
        canvas.paste(Image.fromarray(renderer.render(scene)[0]), (slot * (RENDER_SIZE + 8), 0))
    renderer.delete()
    out = io.BytesIO()
    canvas.save(out, format="PNG")
    return out.getvalue()


def orange_cells(image, cell: int = 28) -> tuple[int, int]:
    """What the vision tokens (one per cell x cell pixels) get of the orange fracture surface:
    (cells that are at least half orange, cells with any orange)."""
    rgb = np.asarray(image.convert("RGB"), dtype=float)
    orange = (rgb[..., 0] > 1.5 * rgb[..., 1]) & (rgb[..., 0] > 1.5 * rgb[..., 2]) & (rgb[..., 0] > 60)
    height, width = orange.shape[0] // cell * cell, orange.shape[1] // cell * cell
    share = orange[:height, :width].reshape(height // cell, cell, width // cell, cell).mean(axis=(1, 3))
    return int((share >= 0.5).sum()), int((share > 0).sum())
