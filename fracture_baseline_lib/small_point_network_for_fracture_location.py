"""A small point network that is taught where a piece is really broken.

Input: 1,024 surface points of the piece, each with position and normal (6 numbers). It never sees
the flag that says which points lie on the fracture surface: that flag is what it must predict.
Outputs:
- per point : is this point on the fracture surface?
- location  : the fracture centre in the piece's own frame (3 numbers) and the height of the break
              inside the unbroken object (1 number, 0 = lowest point of the object, 1 = highest)
- class     : the object class (used to turn a height into "upper part" / "lower part" of that class)
"""

import numpy as np
import torch
from torch import nn

WIDTH = 256
EPOCHS = 60
BATCH = 64
POINTS_PER_STEP = 512
JITTER = 0.01
LOCATION_WEIGHT = 5.0          # fixed before training; nothing here was tuned


class FractureLocationNetwork(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.per_point = nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(),
                                       nn.Linear(128, WIDTH), nn.ReLU())
        self.summary = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.ReLU())
        self.point_out = nn.Sequential(nn.Linear(2 * WIDTH, 128), nn.ReLU(), nn.Linear(128, 1))
        self.location_out = nn.Linear(WIDTH, 4)
        self.class_out = nn.Linear(WIDTH, n_classes)

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """[batch, n, 6] -> (point scores [batch, n], location [batch, 4], class scores [batch, classes])."""
        features = self.per_point(points)
        summary = self.summary(torch.cat([features.max(dim=1).values, features.mean(dim=1)], dim=-1))
        with_summary = torch.cat([features, summary[:, None].expand(-1, features.shape[1], -1)], dim=-1)
        return self.point_out(with_summary).squeeze(-1), self.location_out(summary), self.class_out(summary)


@torch.no_grad()
def predict_all(model: FractureLocationNetwork, data: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (point probabilities [pieces, n], location [pieces, 4], predicted class [pieces]) on all points."""
    model.eval()
    point_parts, location_parts, class_parts = [], [], []
    for start in range(0, len(data), 256):
        point_scores, location, class_scores = model(data[start:start + 256, :, :6].float())
        point_parts.append(torch.sigmoid(point_scores).cpu().numpy())
        location_parts.append(location.cpu().numpy())
        class_parts.append(class_scores.argmax(1).cpu().numpy())
    return np.concatenate(point_parts), np.concatenate(location_parts), np.concatenate(class_parts)


def train_fracture_location_network(points: np.ndarray, location: np.ndarray, class_ids: np.ndarray,
                                    fit: np.ndarray, seed: int = 0) -> tuple:
    """points [pieces, 1024, 7] (the 7th number is the fracture flag), location [pieces, 4].
    Trains on the `fit` pieces only, for a fixed number of epochs. Returns (model, data on the device, log)."""
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = torch.from_numpy(points).to(device)
    target = torch.from_numpy(location).float().to(device)
    classes = torch.from_numpy(class_ids).long().to(device)
    fit_index = torch.from_numpy(fit).to(device)
    share_on_fracture = float(points[fit][..., 6].astype(np.float32).mean())
    positive_weight = torch.tensor(min((1 - share_on_fracture) / max(share_on_fracture, 1e-6), 20.0), device=device)
    model = FractureLocationNetwork(int(class_ids.max()) + 1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    steps_per_epoch = (len(fit_index) + BATCH - 1) // BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, total_steps=EPOCHS * steps_per_epoch)
    generator = torch.Generator(device=device).manual_seed(seed)
    log = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = fit_index[torch.randperm(len(fit_index), device=device, generator=generator)]
        for start in range(0, len(order), BATCH):
            batch = order[start:start + BATCH]
            keep = torch.randperm(data.shape[1], device=device, generator=generator)[:POINTS_PER_STEP]
            chunk = data[batch][:, keep].float()
            x, on_fracture = chunk[..., :6].clone(), chunk[..., 6]
            x[..., :3] += JITTER * torch.randn(x[..., :3].shape, device=device, generator=generator)
            point_scores, predicted_location, class_scores = model(x)
            losses = (nn.functional.binary_cross_entropy_with_logits(point_scores, on_fracture, pos_weight=positive_weight),
                      nn.functional.smooth_l1_loss(predicted_location, target[batch]),
                      nn.functional.cross_entropy(class_scores, classes[batch]))
            loss = losses[0] + LOCATION_WEIGHT * losses[1] + losses[2]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        if epoch % 10 == 0:
            log.append({"epoch": epoch, "last_batch_point_loss": round(float(losses[0].detach()), 4),
                        "last_batch_location_loss": round(float(losses[1].detach()), 5), "last_batch_class_loss": round(float(losses[2].detach()), 4)})
            print(log[-1], flush=True)
    return model, data, {"log": log, "share_of_points_on_fracture_in_fit": round(share_on_fracture, 4),
                         "weights": sum(p.numel() for p in model.parameters())}
