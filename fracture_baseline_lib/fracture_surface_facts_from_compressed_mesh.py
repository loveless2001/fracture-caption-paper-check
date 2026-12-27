"""Where a piece is really broken, read from the compressed Breaking Bad files.

The fine mesh of an unbroken object is made of small cells. A wall between two cells is stored as
two coincident faces, one per cell. For one fracture, a face of a piece is a FRACTURE face when the
coincident face belongs to a cell of another piece; a face with no coincident partner lies on the
outside of the unbroken object. That gives the true fracture surface of every piece without any
caption or image.

Facts returned per piece (positions are fractions of the unbroken object's bounding box, 0..1 per axis):
- centre  : area-weighted centre of the piece's fracture faces
- spread  : area-weighted standard deviation of those faces' centres
- fracture_share_of_piece_surface : fracture area / (fracture area + outside area of the piece)
- piece_share_of_object_outside   : outside area of the piece / outside area of the whole object
- pieces_in_fracture              : how many pieces the object broke into in this fracture
- rest_centre : area-weighted centre of the object's outside surface that is NOT on this piece (when a
  small part is missing this is where the missing part was; a check on `centre` that uses no fracture face)
Facts about the unbroken object, repeated on each of its pieces (used to find which way is up):
- object_extent        : size of the bounding box per axis
- object_radius_at_low_end / _at_high_end : per axis, mean distance of the outside surface from the
  box's centre line within the lowest / highest quarter along that axis (a bottle is thin at its neck)
"""

import io
import zipfile
import zlib

import numpy as np
from scipy.sparse import load_npz

from fracture_baseline_lib.piece_points_from_compressed_mesh import (coincident_partner, read_plain_obj,
                                                                        sample_points_with_normals)


def fracture_facts_of_wanted_pieces(zip_path: str, base: str, wanted: list[list], with_points: bool = False,
                                    with_meshes: bool = False) -> list[dict]:
    """wanted: [[fracture folder, piece number, piece path], ...] of one unbroken object ('Bowl/<mesh id>').

    with_points adds, per piece, what a network needs to learn where the break is:
    - points [1024, 7] float16: position and normal in the piece's own frame (centred, unit sphere),
      and 1 when the point lies on a fracture face, else 0
    - centre_in_piece_frame: the fracture centre in that same frame
    with_meshes adds, per piece, what a renderer needs (coordinates as stored in the dataset):
    - mesh      : {'vertices', 'faces', 'fracture' (1 per fracture face, else 0)} of the piece
    - base_mesh : {'vertices', 'faces'} of the unbroken object's outside surface
    """
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        mesh_name = next((n for n in names if n.endswith(f"/{base}/compressed_mesh.obj")), None)
        if mesh_name is None:
            return []
        folder = mesh_name.rsplit("/", 1)[0]
        vertices, faces = read_plain_obj(archive.read(mesh_name).decode())
        cell_of_vertex = load_npz(io.BytesIO(archive.read(f"{folder}/compressed_data.npz")))
        partner = coincident_partner(vertices, faces)
        corners = vertices[faces]
        area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        raw_face_centre = corners.mean(axis=1)
        face_centre = (raw_face_centre - low) / np.where(high - low > 0, high - low, 1.0)
        outside = partner < 0
        outside_centre = face_centre[outside]
        offset = (corners[outside].mean(axis=1) - (low + high) / 2)
        radius_at = {end: [round(float(np.linalg.norm(np.delete(offset, axis, axis=1)[pick(outside_centre[:, axis])], axis=1).mean()), 5)
                           if pick(outside_centre[:, axis]).any() else 0.0 for axis in range(3)]
                     for end, pick in (("low", lambda h: h < 0.25), ("high", lambda h: h > 0.75))}
        object_facts = {"object_extent": (high - low).round(5).tolist(),
                        "object_radius_at_low_end": radius_at["low"], "object_radius_at_high_end": radius_at["high"]}
        facts = []
        by_fracture: dict[str, list] = {}
        for fracture, piece, path in wanted:
            by_fracture.setdefault(fracture, []).append((piece, path))
        for fracture, items in by_fracture.items():
            member = f"{folder}/{fracture}/compressed_fracture.npy"
            if member not in names:
                continue
            piece_of_cell = np.load(io.BytesIO(archive.read(member)))
            piece_of_face = np.rint(cell_of_vertex @ piece_of_cell)[faces[:, 0]]
            broken = ~outside & (piece_of_face != piece_of_face[np.where(outside, 0, partner)])
            for piece, path in items:
                own = piece_of_face == piece
                fracture_area = area[own & broken]
                if not len(fracture_area) or fracture_area.sum() <= 0:
                    continue
                weights = fracture_area / fracture_area.sum()
                centres = face_centre[own & broken]
                centre = weights @ centres
                facts.append({
                    "path": path,
                    "centre": centre.round(4).tolist(),
                    "spread": np.sqrt(weights @ (centres - centre) ** 2).round(4).tolist(),
                    "fracture_share_of_piece_surface": round(float(fracture_area.sum() / (fracture_area.sum() + area[own & outside].sum())), 4),
                    "piece_share_of_object_outside": round(float(area[own & outside].sum() / area[outside].sum()), 4),
                    "pieces_in_fracture": int(len(np.unique(piece_of_cell))),
                    "rest_centre": ((area[~own & outside] / max(area[~own & outside].sum(), 1e-12)) @ face_centre[~own & outside]).round(4).tolist(),
                    **object_facts,
                })
                surface = own & (outside | broken)                          # walls inside the piece are left out
                used, local_faces = np.unique(faces[surface], return_inverse=True)
                if with_meshes:
                    base_used, base_faces = np.unique(faces[outside], return_inverse=True)
                    facts[-1]["mesh"] = {"vertices": vertices[used], "faces": local_faces.reshape(-1, 3),
                                         "fracture": broken[surface].astype(int)}
                    facts[-1]["base_mesh"] = {"vertices": vertices[base_used], "faces": base_faces.reshape(-1, 3)}
                if with_points:
                    points, chosen, centroid, radius = sample_points_with_normals(
                        vertices[used], local_faces.reshape(-1, 3), np.random.default_rng(zlib.crc32(path.encode())), details=True)
                    facts[-1]["points"] = np.concatenate([points, broken[surface][chosen][:, None]], axis=1).astype(np.float16)
                    facts[-1]["centre_in_piece_frame"] = (((weights @ raw_face_centre[own & broken]) - centroid) / radius).round(4).tolist()
    return facts
