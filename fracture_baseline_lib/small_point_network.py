"""A small point network (about a quarter of a million weights) that looks at a fractured piece.

Input: 1,024 surface points of the piece, each with position and normal (6 numbers).
It is trained to name the object class (11 classes) and the unbroken object the piece comes from.
Two things are read from it for captioning: the predicted class, and a 256-number summary of the
piece that is used to find the most similar training piece.
"""

import numpy as np
import torch
from torch import nn

WIDTH = 256
EPOCHS = 60
BATCH = 64
POINTS_PER_STEP = 512          # a random half of the points at every training step
JITTER = 0.01


class SmallPointNetwork(nn.Module):
    def __init__(self, n_classes: int, n_objects: int):
        super().__init__()
        self.per_point = nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(),
                                       nn.Linear(128, WIDTH), nn.ReLU())
        self.summary = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.ReLU())
        self.dropout = nn.Dropout(0.3)
        self.class_out = nn.Linear(WIDTH, n_classes)
        self.object_out = nn.Linear(WIDTH, n_objects)

    def embed(self, points: torch.Tensor) -> torch.Tensor:
        """[batch, points, 6] -> [batch, WIDTH]; the order of the points does not matter."""
        features = self.per_point(points)
        return self.summary(torch.cat([features.max(dim=1).values, features.mean(dim=1)], dim=-1))

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        summary = self.dropout(self.embed(points))
        return self.class_out(summary), self.object_out(summary)


@torch.no_grad()
def embed_all(model: SmallPointNetwork, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> (summaries, class scores, object scores) for all pieces, in evaluation mode."""
    model.eval()
    parts = [model.embed(points[i:i + 512].float()) for i in range(0, len(points), 512)]
    summary = torch.cat(parts)
    return summary, model.class_out(summary), model.object_out(summary)


def train_small_point_network(points: np.ndarray, class_ids: np.ndarray, object_ids: np.ndarray,
                              fit: np.ndarray, held_out: np.ndarray, seed: int = 0) -> tuple:
    """Train on the `fit` pieces only. `held_out` pieces are used to report accuracy, never to choose
    anything: the number of epochs and all sizes are fixed above. object_ids of -1 are ignored.

    Returns (model, points on the device, log of held-out accuracy every 10 epochs).
    """
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = torch.from_numpy(points).to(device)                               # float16, cast per batch
    classes = torch.from_numpy(class_ids).long().to(device)
    objects = torch.from_numpy(object_ids).long().to(device)
    fit_index = torch.from_numpy(fit).to(device)
    held_index = torch.from_numpy(held_out).to(device)
    model = SmallPointNetwork(int(class_ids.max()) + 1, int(object_ids.max()) + 1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    steps_per_epoch = (len(fit_index) + BATCH - 1) // BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, total_steps=EPOCHS * steps_per_epoch)
    object_loss = nn.CrossEntropyLoss(ignore_index=-1)
    generator = torch.Generator(device=device).manual_seed(seed)
    log = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = fit_index[torch.randperm(len(fit_index), device=device, generator=generator)]
        for start in range(0, len(order), BATCH):
            batch = order[start:start + BATCH]
            keep = torch.randperm(data.shape[1], device=device, generator=generator)[:POINTS_PER_STEP]
            x = data[batch][:, keep].float()
            x[..., :3] += JITTER * torch.randn(x[..., :3].shape, device=device, generator=generator)
            class_scores, object_scores = model(x)
            loss = nn.functional.cross_entropy(class_scores, classes[batch]) + object_loss(object_scores, objects[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        if epoch % 10 == 0:
            _, class_scores, object_scores = embed_all(model, data[held_index])
            known = objects[held_index] >= 0
            log.append({"epoch": epoch, "last_batch_loss": round(float(loss), 4),
                        "held_out_class_accuracy": round(float((class_scores.argmax(1) == classes[held_index]).float().mean()), 4),
                        "held_out_object_accuracy": round(float((object_scores.argmax(1) == objects[held_index])[known].float().mean()), 4)})
            print(log[-1], flush=True)
    return model, data, log


def nearest_training_piece(test_summary: torch.Tensor, train_summary: torch.Tensor) -> np.ndarray:
    """Index of the most similar training piece for every test piece (cosine of the summaries)."""
    a = nn.functional.normalize(test_summary, dim=-1)
    b = nn.functional.normalize(train_summary, dim=-1)
    return (a @ b.T).argmax(dim=1).cpu().numpy()
