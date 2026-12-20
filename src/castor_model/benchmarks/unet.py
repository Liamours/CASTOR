"""Four-band adaptation of the Landsat OLI SR MoCo ResNet-50 for U-Net regression."""

import copy
import random
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch import nn
from torchvision.models import resnet50

from castor_model.geospatial.raster import block_mean_2d


def stage(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SpatialRegressor(nn.Module):
    def __init__(self, weights):
        super().__init__()
        state = torch.load(weights, map_location="cpu", weights_only=True)
        # Band order B1..B7. Keep B2 (blue), B3, B4 and B5 (NIR).
        assert state["conv1.weight"].shape[1] == 7
        state["conv1.weight"] = state["conv1.weight"][:, 1:5].clone()
        e = resnet50(weights=None)
        e.fc = nn.Identity()
        e.conv1 = nn.Conv2d(4, 64, 7, 2, 3, bias=False)
        e.load_state_dict(state, strict=True)
        self.encoder = e
        self.up = nn.ModuleList(
            [
                stage(2048 + 1024, 256),
                stage(256 + 512, 128),
                stage(128 + 256, 64),
                stage(64 + 64, 32),
                stage(32 + 4, 16),
            ]
        )
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        e = self.encoder
        a = e.relu(e.bn1(e.conv1(x)))
        b = e.layer1(e.maxpool(a))
        c = e.layer2(b)
        d = e.layer3(c)
        z = e.layer4(d)
        for skip, layer in zip([d, c, b, a, x], self.up):
            z = nn.functional.interpolate(
                z, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            z = layer(torch.cat([z, skip], dim=1))
        return self.head(z)[:, 0]


def optical(scene, directory):
    path = Path(directory)
    channels = []
    with rasterio.open(path / f"{scene}_qa_pixel.tif") as qa:
        mask = (qa.read(1) & 191) == 0
        for key in ("blue", "green", "red", "nir08"):
            with rasterio.open(path / f"{scene}_{key}.tif") as src:
                assert (qa.shape, qa.crs, qa.transform) == (
                    src.shape,
                    src.crs,
                    src.transform,
                )
                raw = src.read(1).astype(np.float32)
                x = np.where(mask & (raw > 0), raw * 0.0000275 - 0.2, np.nan)
                channels.append(block_mean_2d(x, 3))
    return np.stack(channels, axis=-1)


def tiles(data, train, val, test, cfg):
    r, c, group = (data[k] for k in ("row", "col", "block"))
    grid = optical(cfg["scene"], cfg["directory"])
    rr0, cc0 = np.indices(grid.shape[:2])
    stride = int((c.max() - c.min()) * 90 // 1000) + 1
    blocks = (r.max() - rr0) * 90 // 1000 * stride + (cc0 - c.min()) * 90 // 1000
    assert np.array_equal(blocks[r, c], group)
    x = grid[r[train], c[train]]
    assert np.isfinite(x).all()
    grid = np.nan_to_num((grid - x.mean(0)) / x.std(0))
    y = data["observed"]
    mu, sigma = y[train].mean(), y[train].std()
    partitions = []
    for indices in (train, val, test):
        groups, b = np.unique(group[indices], return_inverse=True)
        top, left = np.full(len(groups), r.max()), np.full(len(groups), c.max())
        rows, cols = np.nonzero(np.isin(blocks, groups))
        tiles = np.searchsorted(groups, blocks[rows, cols])
        np.minimum.at(top, tiles, rows)
        np.minimum.at(left, tiles, cols)
        rr, cc = r[indices] - top[b] + 10, c[indices] - left[b] + 10
        assert rr.max() < 32 and cc.max() < 32
        image = np.zeros((len(groups), 32, 32, 4), np.float32)
        label = np.full(image.shape[:3], np.nan, np.float32)
        image[tiles, rows - top[tiles] + 10, cols - left[tiles] + 10] = grid[rows, cols]
        if indices is not test:
            label[b, rr, cc] = (y[indices] - mu) / sigma
        partitions.append(
            (
                torch.from_numpy(image).permute(0, 3, 1, 2).contiguous().cuda(),
                torch.from_numpy(label).cuda(),
                (b, rr, cc),
            )
        )
    return partitions, mu, sigma


def train_tiles(data, train, val, test, seed, cfg, hp):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(hp["max_vram_fraction"])
    (training, validation, heldout), mu, sigma = tiles(data, train, val, test, cfg)
    net = SpatialRegressor(cfg["weights"]).cuda()
    opt = torch.optim.AdamW(
        [
            dict(params=net.encoder.parameters(), lr=hp["backbone_lr"]),
            dict(params=net.up.parameters(), lr=hp["head_lr"]),
            dict(params=net.head.parameters(), lr=hp["head_lr"]),
        ],
        weight_decay=hp["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda")
    batch = cfg["unet_batch"]
    history = []
    best, chosen = np.inf, 0

    @torch.no_grad()
    def infer(x):
        net.eval()
        return torch.cat([net(part) for part in x.split(batch)])

    for epoch in range(1, hp["epochs"] + 1):
        net.train()
        x, y, _ = training
        for idx in torch.randperm(len(x)).split(batch):
            if len(idx) == 1:
                # Freeze batch statistics on singleton batches at the 1 x 1 bottleneck.
                net.eval()
            opt.zero_grad(set_to_none=True)
            mask = torch.isfinite(y[idx])
            with torch.autocast("cuda"):
                loss = nn.functional.mse_loss(net(x[idx])[mask], y[idx][mask])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        vx, vy, _ = validation
        vm = torch.isfinite(vy)
        score = float((infer(vx)[vm] - vy[vm]).square().mean().sqrt().item() * sigma)
        history.append(score)
        if score < best:
            best, chosen = score, epoch
            saved = copy.deepcopy(net.state_dict())
        elif epoch - chosen >= hp["patience"]:
            break
    assert chosen
    net.load_state_dict(saved)
    tx, _, positions = heldout
    pred = infer(tx).cpu().numpy()[positions] * sigma + mu
    return pred, dict(
        best_iteration=chosen, validation_rmse=history, ndvi_increase_rate=None
    )
