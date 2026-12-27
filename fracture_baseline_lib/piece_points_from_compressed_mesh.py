"""Rebuild fractured pieces from the compressed Breaking Bad files and sample points on them.

The compressed dataset stores, per unbroken object, one fine mesh made of many small cells
(compressed_mesh.obj), a sparse matrix that says which cell every fine vertex belongs to
(compressed_data.npz) and, per fracture, the piece number of every cell (compressed_fracture.npy).
A piece is the union of its cells. The dataset's own decompress.py removes the walls between cells
of the same piece with libigl; `piece_surface` does the same with NumPy: merge identical vertices,
then drop every face that occurs an even number of times (an inner wall is two coincident faces).

Members are read straight from the dataset zip, so nothing is unpacked to disk.
"""

import io
import zipfile
import zlib

import numpy as np
from scipy.sparse import load_npz

N_POINTS = 1024


def read_plain_obj(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles in file order (the cell matrix is indexed by that order)."""
    vertices, faces = [], []
    for line in text.splitlines():
        if line.startswith("v "):
            vertices.append(line.split()[1:4])
        elif line.startswith("f "):
            faces.append([token.split("/")[0] for token in line.split()[1:4]])
    return np.array(vertices, dtype=np.float64), np.array(faces, dtype=np.int64) - 1


def piece_surface(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outer surface of one piece: identical vertices merged, walls between its cells removed."""
    used, faces = np.unique(faces, return_inverse=True)
    faces = faces.reshape(-1, 3)
    merged, index = np.unique(vertices[used], axis=0, return_inverse=True)
    faces = index.reshape(-1)[faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    _, first, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    return merged, faces[np.sort(first[counts % 2 == 1])]


def is_closed_surface(faces: np.ndarray) -> bool:
    """True when every edge is shared by exactly two faces (a check on the rebuilt piece)."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(len(counts)) and bool((counts == 2).all())


def coincident_partner(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """For every face the index of the one other face with the same three positions, or -1."""
    _, vertex_id = np.unique(vertices, axis=0, return_inverse=True)
    keys = np.sort(vertex_id.reshape(-1)[faces], axis=1)
    _, group, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    group = group.reshape(-1)
    order = np.argsort(group, kind="stable")
    partner = np.full(len(faces), -1, dtype=np.int64)
    pair_start = np.flatnonzero((counts[group[order]] == 2) & (np.r_[True, group[order][1:] != group[order][:-1]]))
    first, second = order[pair_start], order[pair_start + 1]
    partner[first], partner[second] = second, first
    return partner


def sample_points_with_normals(vertices: np.ndarray, faces: np.ndarray, rng: np.random.Generator, details: bool = False):
    """[N_POINTS, 6]: position and face normal of points drawn evenly over the surface.
    With details: (points, index of the face each point lies on, centroid, radius), so that other
    positions can be put into the same frame.

    The piece is first moved to its vertex centroid and scaled to a unit bounding sphere, as the
    paper's code does (normalize_mesh). Its orientation is left as stored in the dataset.
    """
    centroid = vertices.mean(axis=0)
    vertices = vertices - centroid
    radius = max(float(np.linalg.norm(vertices, axis=1).max()), 1e-8)
    vertices = vertices / radius
    corners = vertices[faces]                                               # [F, 3, 3]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    chosen = rng.choice(len(faces), size=N_POINTS, p=double_area / double_area.sum())
    u, v = rng.random(N_POINTS), rng.random(N_POINTS)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    tri = corners[chosen]
    points = tri[:, 0] + u[:, None] * (tri[:, 1] - tri[:, 0]) + v[:, None] * (tri[:, 2] - tri[:, 0])
    normals = cross[chosen] / double_area[chosen, None]
    sampled = np.concatenate([points, normals], axis=1)
    return (sampled, chosen, centroid, radius) if details else sampled


def points_of_wanted_pieces(zip_path: str, base: str, wanted: list[list]) -> dict:
    """Points for the wanted pieces of one unbroken object.

    base   : 'Bowl/<mesh id>'
    wanted : [[fracture folder, piece number, piece path], ...]
    Returns {'paths', 'points' float16 [k, N_POINTS, 6], 'closed' (how many are closed surfaces),
             'missing' ([piece path, reason] for pieces not found in the dataset)}.
    """
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        mesh_name = next((n for n in names if n.endswith(f"/{base}/compressed_mesh.obj")), None)
        if mesh_name is None:
            return {"paths": [], "points": np.zeros((0, N_POINTS, 6), np.float16), "closed": 0,
                    "missing": [[w[2], "object not in the dataset"] for w in wanted]}
        folder = mesh_name.rsplit("/", 1)[0]
        vertices, faces = read_plain_obj(archive.read(mesh_name).decode())
        cell_of_vertex = load_npz(io.BytesIO(archive.read(f"{folder}/compressed_data.npz")))
        assert cell_of_vertex.shape[0] == len(vertices), (base, cell_of_vertex.shape, len(vertices))
        out = {"paths": [], "points": [], "closed": 0, "missing": []}
        by_fracture: dict[str, list] = {}
        for fracture, piece, path in wanted:
            by_fracture.setdefault(fracture, []).append((piece, path))
        for fracture, items in by_fracture.items():
            member = f"{folder}/{fracture}/compressed_fracture.npy"
            if member not in names:
                out["missing"] += [[path, "fracture not in the dataset"] for _, path in items]
                continue
            piece_of_cell = np.load(io.BytesIO(archive.read(member)))
            piece_of_face = np.rint(cell_of_vertex @ piece_of_cell)[faces[:, 0]]
            for piece, path in items:
                own = faces[piece_of_face == piece]
                surface_vertices, surface_faces = piece_surface(vertices, own) if len(own) else (None, own)
                if not len(surface_faces):
                    out["missing"].append([path, f"no faces for this piece number (pieces 0..{int(piece_of_face.max())})"])
                    continue
                rng = np.random.default_rng(zlib.crc32(path.encode()))   # same points on every run
                out["points"].append(sample_points_with_normals(surface_vertices, surface_faces, rng))
                out["paths"].append(path)
                out["closed"] += is_closed_surface(surface_faces)
    out["points"] = np.asarray(out["points"], dtype=np.float16).reshape(-1, N_POINTS, 6)
    return out
