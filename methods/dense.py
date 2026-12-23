"""Native-grid FCOS detector with an auxiliary box-interior task for XBAT+."""
import torch
from torch import nn
from torch.nn import functional as F


GRID, STRIDE = 48, 14
PAD, SCALE = 0.6, 3.6  # A point up to half a cell outside a thin box is legal.


def block(inp, out, kernel=3):
    return nn.Sequential(
        nn.Conv2d(inp, out, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out),
        nn.SiLU(),
    )


class Head(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.project = block(channels, 112, 1)
        self.drop = nn.Dropout2d(0.12)
        self.local = nn.Sequential(block(112, 112), block(112, 112))
        self.coarse = nn.Sequential(
            nn.AvgPool2d(2), block(112, 112), block(112, 112),
        )
        self.cls = nn.Sequential(block(112, 64), nn.Conv2d(64, 2, 1))
        self.box = nn.Sequential(block(112, 80), nn.Conv2d(80, 5, 1))
        for layer in (self.cls[-1], self.box[-1]):
            nn.init.normal_(layer.weight, std=0.015)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.cls[-1].bias, -3.5)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        if not torch.is_autocast_enabled():
            x = x.to(self.project[0].weight.dtype)
        x = self.drop(self.project(x))
        x = x + self.local(x)
        x = x + F.interpolate(self.coarse(x), size=(GRID, GRID), mode="bilinear",
                              align_corners=False)
        return torch.cat((self.cls(x), self.box(x)), 1).permute(0, 2, 3, 1).float()


def grid(device):
    p = torch.arange(GRID, device=device, dtype=torch.float32) + 0.5
    y, x = torch.meshgrid(p, p, indexing="ij")
    return torch.stack((x, y), -1)


def targets(boxes):
    points = grid("cpu").reshape(-1, 1, 2)
    out = torch.zeros(len(boxes), GRID * GRID, 7)
    for i, labels in enumerate(boxes):
        b = torch.as_tensor(labels, dtype=torch.float32).reshape(-1, 4) / STRIDE
        b = b.clamp(0, GRID)
        b = b[(b[:, 2:] > b[:, :2]).all(-1)]
        if not len(b):
            continue
        size = b[:, 2:] - b[:, :2]
        offset = points - (b[:, :2] + b[:, 2:]) * 0.5
        # Fraction of each patch covered by a box, including subpatch objects.
        covered = (torch.minimum(points + 0.5, b[:, 2:]) -
                   torch.maximum(points - 0.5, b[:, :2])).clamp(0, 1)
        out[i, :, 1] = area(covered).amax(1)

        # Center sampling scales independently along the two axes of a battery.
        radius = (size * 0.36).clamp(0.51, 3.5)
        dist = offset.abs() / radius
        cost = dist.square().sum(-1).masked_fill((dist > 1).any(-1), torch.inf)
        best, index = cost.min(1)
        cells = torch.where(best.isfinite())[0]
        match = index[cells]
        sides = torch.cat((points[cells, 0] - b[match, :2],
                           b[match, 2:] - points[cells, 0]), -1)
        out[i, cells, 0] = 1
        out[i, cells, 2:6] = ((sides + PAD) / SCALE).log()
        # Weight center points most, with diminishing returns for extra cells.
        central = 1 / (1 + best[cells])
        mass = torch.bincount(match, weights=central, minlength=len(b))
        out[i, cells, 6] = central * (10 / mass[match]).sqrt().clamp(max=4)
    return out.view(len(boxes), GRID, GRID, 7)


def area(wh):
    return wh[..., 0] * wh[..., 1]


def bounds(encoded):
    d = encoded.clamp(-5, 3).exp() * SCALE - PAD
    return -d[..., :2], d[..., 2:]


def focal(logit, target):
    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    return bce * (logit.sigmoid() - target).square()


def loss(raw, t):
    pos, mask, weight = t[..., 0], t[..., 1], t[..., 6]
    norm = weight.sum().clamp_min(4 * len(t))
    cls = (focal(raw[..., 0], pos) * (1 - pos + weight)).sum() / norm
    # Average the auxiliary supervision per image to limit large-box dominance.
    interior = (focal(raw[..., 1], mask).sum((1, 2)) /
                mask.sum((1, 2)).clamp_min(16)).mean()

    pred, gt = raw[..., 2:6], t[..., 2:6]
    lo, hi = bounds(pred)
    a, z = bounds(gt)
    inter = area((torch.minimum(hi, z) - torch.maximum(lo, a)).clamp_min(0))
    union = (area((hi - lo).clamp_min(0)) + area(z - a) - inter).clamp_min(1e-6)
    outer = area(torch.maximum(hi, z) - torch.minimum(lo, a)).clamp_min(1e-6)
    iou = inter / union
    giou_loss = 1 - iou + (outer - union) / outer
    aux = F.smooth_l1_loss(pred, gt, beta=0.25, reduction="none").mean(-1)
    quality = F.binary_cross_entropy_with_logits(
        raw[..., 6], ((iou.detach() - 0.5) * 12).sigmoid(), reduction="none")
    reg = (weight * (2 * giou_loss + 0.65 * aux + 0.5 * quality)).sum() / norm
    return cls + reg + 0.25 * interior


def decode(raw):
    p = grid(raw.device)
    lo, hi = bounds(raw[..., 2:6])
    boxes = (STRIDE * torch.cat((p + lo, p + hi), -1)).clamp(0, GRID * STRIDE)
    score = raw[..., 0].sigmoid() * raw[..., 6].sigmoid().pow(0.6)
    score = score.masked_fill((boxes[..., 2:] <= boxes[..., :2]).any(-1), 0)
    score, idx = score.flatten(1).topk(128, dim=1)
    boxes = boxes.flatten(1, 2).gather(1, idx[..., None].expand(-1, -1, 4))

    # Refine the candidate edges by averaging only strongly overlapping votes.
    lo, hi = boxes[..., :2], boxes[..., 2:]
    inter = area((torch.minimum(hi[:, :, None], hi[:, None]) -
                  torch.maximum(lo[:, :, None], lo[:, None])).clamp_min(0))
    size = area((hi - lo).clamp_min(0))
    iou = inter / (size[:, :, None] + size[:, None] - inter).clamp_min(1e-6)
    votes = (iou - 0.55).clamp_min(0) * score[:, None].square()
    mass = votes.sum(-1, keepdim=True)
    refined = torch.bmm(votes, boxes) / mass.clamp_min(1e-12)
    boxes = torch.where(mass > 1e-12, torch.lerp(boxes, refined, 0.8), boxes)
    return torch.cat((boxes, score[..., None]), -1)
