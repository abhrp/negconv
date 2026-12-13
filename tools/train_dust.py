"""Train negconv/models/dust.onnx, the dust detector.

    pip install torch onnx onnxscript
    python tools/train_dust.py PHOTO_FOLDER      (about 20 minutes on an M5 Pro)

PHOTO_FOLDER: ordinary clean digital photos (no old scans: their real dust would
be taught as picture). The shipped model used 213 public domain photos from the
PD12M dataset (CC0 / public domain mark).

Every sample is simulated: photo -> camera lens blur -> film density, negative or
slide -> grain -> dust and hairs that block light -> scanner blur and clipping.
Lights, stars and wires are drawn into the *picture*, so the network learns
that small and bright is not enough to be dust.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from negconv.dust import MODEL_PATH, features  # noqa: E402

SIZE = 320            # simulated patch
CUT = 32              # its edge is dropped, like tile overlaps in use


def _curve(rng, n, size, step=3.0, bend=0.12):
    """A wandering line, as points (n, 2)."""
    angle = rng.uniform(0, 2 * np.pi)
    turn = np.cumsum(rng.normal(0, bend * 0.25, n)) + rng.normal(0, bend * 0.5)
    angles = angle + np.cumsum(turn)
    start = rng.uniform(0, size, 2)
    return start + np.cumsum(np.stack([np.cos(angles), np.sin(angles)], 1) * step, 0)


def draw_dust(rng: np.random.Generator, size: int, amount: float) -> np.ndarray:
    """How much light dust blocks, 0..1."""
    total = np.zeros((size, size), np.float32)
    for _ in range(rng.poisson(amount)):
        S = 4                                                    # drawn large, then averaged: smooth thin shapes
        kind = rng.choice(["speck", "fibre", "scratch"], p=[0.62, 0.26, 0.12])
        if kind == "speck":
            r = float(np.exp(rng.uniform(np.log(0.8), np.log(9))))
            c = rng.uniform(0, size, 2)
            k = rng.integers(6, 14)
            a = np.sort(rng.uniform(0, 2 * np.pi, k))
            rad = r * rng.uniform(0.5, 1.3, k)
            stretch = np.array([1.0, rng.uniform(0.4, 1.0)])
            pts = c + np.stack([np.cos(a), np.sin(a)], 1) * rad[:, None] * stretch
            lo, hi = np.floor(c - 2 * r - 6).astype(int), np.ceil(c + 2 * r + 6).astype(int)
            width = None
        else:
            if kind == "fibre":
                pts = _curve(rng, rng.integers(4, 60), size)
                width = rng.uniform(1.0, 4.5)
            else:
                pts = _curve(rng, rng.integers(20, 100), size, bend=0.004)
                width = rng.uniform(0.7, 1.6)
            lo, hi = np.floor(pts.min(0) - 8).astype(int), np.ceil(pts.max(0) + 8).astype(int)
        lo, hi = np.maximum(lo, 0), np.minimum(hi, size)
        if (hi - lo).min() < 2:
            continue
        w, h = hi - lo
        one = np.zeros((h * S, w * S), np.uint8)
        q = np.round((pts - lo) * S).astype(np.int32)
        if width is None:
            cv2.fillPoly(one, [q], 255)
        else:
            cv2.polylines(one, [q], False, 255, max(1, round(width * S)))
        m = cv2.resize(one, (int(w), int(h)), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        blur = rng.uniform(0.4, 1.1) if rng.random() < 0.9 else rng.uniform(1.1, 2.0)  # film's other side: softer
        m = cv2.GaussianBlur(m, (0, 0), blur) * rng.uniform(0.25, 0.97)
        part = total[lo[1]:hi[1], lo[0]:hi[0]]
        np.maximum(part, m, out=part)
    return total


def draw_lights(rng, y: np.ndarray) -> None:
    """Small and thin things that belong to the picture: lamps, stars, wires, wheels,
    lettering, light streaks of one direction, rows of lit windows."""
    size = y.shape[0]
    if rng.random() < 0.5:
        line = _curve(rng, 80, size, step=6, bend=0.01)
        pts = line[:: rng.integers(3, 12)] if rng.random() < 0.5 else rng.uniform(0, size, (rng.integers(1, 40), 2))
        for c in pts:
            cv2.circle(y, tuple(int(v * 8) for v in c), int(8 * np.exp(rng.uniform(np.log(0.6), np.log(6)))),
                       float(rng.uniform(0.6, 1.3)), -1, cv2.LINE_AA, 3)
    for _ in range(rng.integers(0, 5) if rng.random() < 0.5 else 0):
        pts = _curve(rng, rng.integers(5, 100), size, step=5, bend=rng.choice([0.006, 0.03, 0.12]))
        cv2.polylines(y, [np.round(pts * 8).astype(np.int32)], False, float(rng.uniform(0, 1.1)),
                      int(rng.integers(1, 5)), cv2.LINE_AA, 3)
    for _ in range(rng.integers(1, 5) if rng.random() < 0.45 else 0):
        text = "".join(rng.choice(list("ABCDEFGHIJKLMNOPRSTUVWZabcdefghiklmnoprstuvz0123456789.,-: "), rng.integers(3, 18)))
        layer = np.zeros(y.shape, np.uint8)
        cv2.putText(layer, text, tuple(int(v) for v in rng.integers(-40, size, 2)), int(rng.integers(0, 8)),
                    float(np.exp(rng.uniform(np.log(0.35), np.log(2.5)))), 255, int(rng.integers(1, 5)), cv2.LINE_AA)
        turn = cv2.getRotationMatrix2D((size / 2, size / 2), float(rng.uniform(0, 360)), 1.0)
        layer = cv2.warpAffine(layer, turn, (size, size)).astype(np.float32) / 255
        y += layer * (rng.uniform(0, 1.2) - y)
    for _ in range(rng.integers(1, 4) if rng.random() < 0.25 else 0):
        axes = rng.uniform(5, 120, 2) * 8
        cv2.ellipse(y, tuple(int(v * 8) for v in rng.uniform(0, size, 2)), tuple(int(v) for v in axes),
                    float(rng.uniform(0, 180)), 0, float(rng.uniform(60, 360)), float(rng.uniform(0, 1.2)),
                    int(rng.integers(1, 5)), cv2.LINE_AA, 3)
    if rng.random() < 0.3:                                       # camera shake or movement: all streaks alike
        shape = _curve(rng, 6, 0.0001, step=rng.uniform(1, 7), bend=rng.choice([0.0, 0.1]))
        for c in rng.uniform(0, size, (rng.integers(1, 25), 2)):
            cv2.polylines(y, [np.round((shape + c) * 8).astype(np.int32)], False, float(rng.uniform(0.15, 1.3)),
                          int(rng.integers(1, 6)), cv2.LINE_AA, 3)
    if rng.random() < 0.2:
        across, down = rng.uniform(12, 60, 2)
        turn = rng.uniform(0, 2 * np.pi)
        axis = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
        lamp = rng.uniform(-0.45, 0.45, (2, 2)) * [across, down]
        pane, tube, thick = float(rng.uniform(0.1, 0.7)), float(rng.uniform(0.6, 1.3)), int(rng.integers(1, 7))
        for i in range(-12, 12):
            for j in range(-12, 12):
                mid = np.array([i * across, j * down])
                if rng.random() < 0.8:
                    corners = mid + np.array([[-.42, -.42], [.42, -.42], [.42, .42], [-.42, .42]]) * [across, down]
                    cv2.fillPoly(y, [np.round((corners @ axis + size / 2) * 8).astype(np.int32)], pane, cv2.LINE_AA, 3)
                    if rng.random() < 0.7:
                        cv2.polylines(y, [np.round(((mid + lamp) @ axis + size / 2) * 8).astype(np.int32)], False, tube,
                                      thick, cv2.LINE_AA, 3)


def simulate(photo: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One scan patch: density, dust label, and where the label counts."""
    scale = rng.uniform(0.35, 1.0)
    need = int(np.ceil(SIZE / scale))
    h, w = photo.shape
    need = min(need, h, w)
    t, l = rng.integers(0, h - need + 1), rng.integers(0, w - need + 1)
    y = cv2.resize(photo[t:t + need, l:l + need], (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    y = np.ascontiguousarray(np.rot90(y, rng.integers(4)))
    if rng.random() < 0.3:
        y = y * rng.uniform(0.05, 0.6)                           # night, under-exposed
    draw_lights(rng, y)
    y = cv2.GaussianBlur(y, (0, 0), rng.uniform(1.1, 3.2))       # the taking lens and the film
    density = rng.uniform(0.6, 2.0) * (y if rng.random() < 0.75 else 1.2 - y) + rng.uniform(0, 0.3)
    grain = cv2.GaussianBlur(rng.normal(size=y.shape).astype(np.float32), (0, 0), rng.uniform(0.5, 1.7))
    strength = np.exp(rng.uniform(np.log(0.004), np.log(0.11)))
    noise = strength * grain / grain.std() * np.sqrt(0.25 + np.clip(y, 0, 1))
    density = density + noise

    dust = draw_dust(rng, SIZE, rng.choice([0, 2, 8, 20], p=[0.3, 0.3, 0.25, 0.15]))
    light = 10.0 ** -density * (1 - dust)
    light = cv2.GaussianBlur(light.astype(np.float32), (0, 0), rng.uniform(0.3, 0.8))
    light = np.minimum(light * 10 ** rng.uniform(0, 0.5), 1.0)   # some scans clip the clear film
    light += rng.normal(0, 0.0015, light.shape)
    added = -np.log10(1 - np.minimum(dust, 0.98))
    visible = np.maximum(0.03, 1.5 * strength)
    label = added > visible
    unclear = (added > 0.3 * visible) & ~label                   # faint dust and soft edges: no opinion
    return -np.log10(np.maximum(light, 1e-4)).astype(np.float32), label, ~unclear


def sample(photos, rng):
    d, label, counts = simulate(photos[rng.integers(len(photos))], rng)
    f = features(d)
    if rng.random() < 0.25:                                      # a corner of the picture, continued by mirroring
        pad = lambda a, **kw: np.pad(a, [(0, 0)] * (a.ndim - 2) + [(CUT, 0)] * 2, **kw)[..., : SIZE - 2 * CUT, : SIZE - 2 * CUT]
        f, label, counts = pad(f, mode="reflect"), pad(label, mode="reflect"), pad(counts, constant_values=False)
        quarter = rng.integers(4)
        f, label, counts = (np.rot90(a, quarter, (-2, -1)).copy() for a in (f, label, counts))
    else:
        f, label, counts = (a[..., CUT:-CUT, CUT:-CUT] for a in (f, label, counts))
    half = lambda a: a.reshape(a.shape[0] // 2, 2, -1, 2)
    y = half(label).max((1, 3))
    return f, y[None].astype(np.float32), half(counts | label).min((1, 3))[None].astype(np.float32)


def build():
    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                             nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))

    class Net(nn.Module):
        """Small U-Net: full-size input, half-size answer."""

        def __init__(self, w=(16, 32, 48, 64)):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(2, w[0], 4, stride=2, padding=1, bias=False),
                                      nn.BatchNorm2d(w[0]), nn.ReLU(True))
            self.down = nn.ModuleList([block(w[0], w[0])] + [block(a, b) for a, b in zip(w, w[1:])])
            self.up = nn.ModuleList([block(a + b, a) for a, b in zip(w, w[1:])])
            self.out = nn.Conv2d(w[0], 1, 1)
            nn.init.constant_(self.out.bias, -4.0)

        def forward(self, x, logits=False):
            x = self.stem(x)
            skips = []
            for i, f in enumerate(self.down):
                x = f(x if i == 0 else nn.functional.max_pool2d(x, 2))
                skips.append(x)
            for f, s in zip(reversed(self.up), reversed(skips[:-1])):
                x = f(torch.cat([s, nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")], 1))
            x = self.out(x)
            return x if logits else torch.sigmoid(x)

    return Net()


class Stream(torch.utils.data.IterableDataset):
    """Endless simulated samples."""

    def __init__(self, photos):
        self.photos = photos

    def __iter__(self):
        cv2.setNumThreads(1)
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([7, info.id if info else 0])
        while True:
            yield sample(self.photos, rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", type=Path)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", type=Path, default=MODEL_PATH)
    args = ap.parse_args()
    photos = [g for f in sorted(args.photos.glob("*.jpg"))
              if min((g := cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)).shape) >= 400]
    print(len(photos), "photos")

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    net = build().to(device)
    print(sum(p.numel() for p in net.parameters()), "weights on", device)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=args.steps)
    loader = torch.utils.data.DataLoader(Stream(photos), args.batch, num_workers=args.workers, persistent_workers=True)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    start, seen = time.time(), []
    for step, (x, y, w) in enumerate(loader, 1):
        x, y, w = x.to(device), y.to(device), w.to(device)
        z = net(x, logits=True)
        p = torch.sigmoid(z)
        dice = 1 - (2 * (p * y * w).sum() + 1) / (((p + y) * w).sum() + 1)
        loss = (bce(z, y, reduction="none") * w).mean() * 5 + dice
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        hit = ((p > 0.5) * y * w).sum()
        seen.append((loss.item(), (hit / (y * w).sum().clamp(1)).item(), (hit / ((p > 0.5) * w).sum().clamp(1)).item()))
        if step % 250 == 0:
            print(f"{step:6d}  loss %.4f  recall %.3f  precision %.3f" % tuple(np.mean(seen[-250:], 0)),
                  f" {time.time() - start:.0f}s", flush=True)
        if step >= args.steps:
            break
    net = net.cpu().eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    size = torch.export.Dim("h", min=2, max=512) * 16, torch.export.Dim("w", min=2, max=512) * 16
    torch.onnx.export(net, (torch.zeros(1, 2, 256, 320),), str(args.out), input_names=["x"], output_names=["p"],
                      dynamic_shapes=({2: size[0], 3: size[1]},),
                      dynamo=True, external_data=False)
    print("wrote", args.out, args.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
