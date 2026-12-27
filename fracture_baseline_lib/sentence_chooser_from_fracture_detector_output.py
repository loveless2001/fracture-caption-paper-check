"""The second half of the cheap chain: a small network that turns the output of a fracture detector into a sentence.

The detector (small_point_network_for_fracture_location.py) says, for a piece, which points lie on
the fracture surface, where the fracture centre is, and which object class it is. Here those
outputs are boiled down to a few dozen numbers, and a small network maps the numbers to a point in
the space of sentences (the CLIP text embedding that the paper's own Ref-Text metric uses). The
sentence handed out is the nearest sentence among the reference captions of the training pieces:
nothing is generated, a sentence is chosen.

Three kinds of input, to see what the fracture adds:
- class_only        : the detector's class probabilities and nothing about the fracture
- detected_fracture : plus the fracture as the detector found it
- true_fracture     : plus the fracture as the dataset records it (what a perfect detector would give)
"""

import time

import numpy as np
import torch
from torch import nn

HIDDEN = 256
EPOCHS = 150
BATCH = 256              # all three fixed before the first run; nothing here was tuned on test pieces
VARIANTS = ("class_only", "detected_fracture", "true_fracture")


@torch.no_grad()
def detector_outputs(model: nn.Module, data: torch.Tensor, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (point probabilities [rows, n], location [rows, 4], class probabilities [rows, classes]) for the given pieces."""
    model.eval()
    parts = ([], [], [])
    for start in range(0, len(rows), 256):
        chunk = data[torch.as_tensor(rows[start:start + 256], device=data.device)][..., :6].float()
        point_scores, location, class_scores = model(chunk)
        for part, value in zip(parts, (torch.sigmoid(point_scores), location, torch.softmax(class_scores, dim=1))):
            part.append(value.cpu().numpy())
    return tuple(np.concatenate(part) for part in parts)


def cross_fitted_detector_outputs(points: np.ndarray, location: np.ndarray, class_ids: np.ndarray, fit: np.ndarray,
                                  rows: np.ndarray, inner: np.ndarray, n_inner: int) -> dict:
    """Detector output for the pieces `fit` followed by `rows`, of the quality the detector has on pieces it never saw.

    The `fit` pieces are dealt into n_inner parts by inner[piece]; each part gets its output from a detector trained on
    the other parts. The `rows` pieces (test) get the mean output of those n_inner detectors.
    -> probability [pieces, n], guess [pieces, 4], class_probability [pieces, classes], detectors, seconds, weights."""
    from fracture_baseline_lib.small_point_network_for_fracture_location import train_fracture_location_network

    both = np.concatenate([fit, rows])
    out = {"probability": np.zeros((len(both), points.shape[1]), dtype=np.float32), "guess": np.zeros((len(both), 4), dtype=np.float32),
           "class_probability": np.zeros((len(both), int(class_ids.max()) + 1), dtype=np.float32), "detectors": [], "seconds": 0.0}
    for part in range(n_inner):
        started = time.time()
        model, data, training = train_fracture_location_network(points, location, class_ids, fit[inner[fit] != part])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out["seconds"] += time.time() - started
        out["weights"] = training["weights"]
        out["detectors"].append(model)
        for wanted, share in ((np.flatnonzero(inner[fit] == part), 1.0), (np.arange(len(fit), len(both)), 1.0 / n_inner)):
            parts = detector_outputs(model, data, both[wanted])
            for key, value in zip(("probability", "guess", "class_probability"), parts):
                out[key][wanted] += share * value
    return out


def numbers_for_the_chooser(points: np.ndarray, point_probability: np.ndarray, location: np.ndarray,
                            class_probability: np.ndarray, with_fracture: bool) -> np.ndarray:
    """points [pieces, n, 6] (position, normal). Returns one row of numbers per piece: the class probabilities and,
    with_fracture, where the fracture points lie (centre, spread, mean normal), how much of the piece they cover,
    the detector's location output and the size of the piece."""
    if not with_fracture:
        return class_probability.astype(np.float32)
    weight = point_probability[..., None] / (point_probability.sum(axis=1)[:, None, None] + 1e-6)
    position, normal = points[..., :3], points[..., 3:6]
    centre = (weight * position).sum(axis=1)
    spread = np.sqrt((weight * (position - centre[:, None]) ** 2).sum(axis=1))
    covered = np.stack([(point_probability > 0.5).mean(axis=1), point_probability.mean(axis=1)], axis=1)
    return np.concatenate([class_probability, centre, spread, (weight * normal).sum(axis=1), covered, location,
                           position.max(axis=1) - position.min(axis=1)], axis=1).astype(np.float32)


class SentenceChooser(nn.Module):
    def __init__(self, n_numbers: int, n_text: int, mean: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.layers = nn.Sequential(nn.Linear(n_numbers, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, n_text))

    def forward(self, numbers: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.layers((numbers - self.mean) / self.scale), dim=-1)


def train_sentence_chooser(numbers: np.ndarray, text_vectors: tuple[np.ndarray, np.ndarray], seed: int = 0) -> tuple[SentenceChooser, dict]:
    """numbers [pieces, k]; text_vectors: the unit-length embeddings of each piece's two reference captions.
    The network is pulled towards both captions of a piece (1 - cosine)."""
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.time()
    x = torch.from_numpy(numbers).to(device)
    targets = [torch.from_numpy(v.astype(np.float32)).to(device) for v in text_vectors]
    model = SentenceChooser(x.shape[1], targets[0].shape[1], x.mean(dim=0), x.std(dim=0) + 1e-6).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    generator = torch.Generator(device=device).manual_seed(seed)
    for _ in range(EPOCHS):
        order = torch.randperm(len(x), device=device, generator=generator)
        for start in range(0, len(order), BATCH):
            batch = order[start:start + BATCH]
            guess = model(x[batch])
            loss = sum((1 - (guess * target[batch]).sum(dim=1)).mean() for target in targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model, {"weights": sum(p.numel() for p in model.parameters()), "seconds": round(time.time() - started, 1),
                   "last_batch_loss": round(float(loss.detach()), 4), "numbers_per_piece": int(x.shape[1])}


@torch.no_grad()
def choose_sentences(model: SentenceChooser, numbers: np.ndarray, pool_vectors: np.ndarray) -> np.ndarray:
    """For every piece the row of the pool sentence whose embedding is nearest to the network's output."""
    device = next(model.parameters()).device
    model.eval()
    guess = model(torch.from_numpy(numbers).to(device))
    pool = torch.from_numpy(pool_vectors.astype(np.float32)).to(device)
    return (guess @ pool.T).argmax(dim=1).cpu().numpy()
