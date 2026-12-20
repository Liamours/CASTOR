"""Vision transformer feature extraction with a validation-selected ridge head."""

import torch
import torch.nn.functional as F
from timm.models.vision_transformer import Block
from torch import nn


class Features(nn.Module):
    """Encode six-band patches using a supplied positional embedding.

    Both initialization modes require encoder.pos_embed of shape (1, 785, 1024).
    Pretrained mode also loads the encoder state from the same mapping.
    """

    def __init__(self, weights, pretrained):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv3d(6, 1024, (1, 16, 16), stride=(1, 16, 16))
        self.cls_token = nn.Parameter(torch.empty(1, 1, 1024))
        self.blocks = nn.Sequential(
            *(
                Block(1024, 16, mlp_ratio=4, qkv_bias=True, norm_layer=nn.LayerNorm)
                for _ in range(24)
            )
        )
        self.norm = nn.LayerNorm(1024)
        if pretrained:
            selected = {key: weights["encoder." + key] for key in self.state_dict()}
            remaining = {
                k.removeprefix("encoder.") for k in weights if k.startswith("encoder.")
            } - set(selected)
            assert remaining == {
                "pos_embed",
                "temporal_embed_enc.scale",
                "location_embed_enc.scale",
            }
            self.load_state_dict(selected, strict=True)
        else:
            nn.init.normal_(self.cls_token, std=0.02)
            nn.init.xavier_uniform_(self.patch_embed.proj.weight.reshape(1024, -1))
            nn.init.zeros_(self.patch_embed.proj.bias)
            for layer in self.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)
        pos = weights["encoder.pos_embed"]
        assert pos.shape == (1, 785, 1024) and torch.isfinite(pos).all()
        first = pos[:, 1:197].transpose(1, 2).reshape(1, 1024, 14, 14)
        small = F.interpolate(first, (3, 3), mode="bicubic", align_corners=True)
        self.register_buffer(
            "position", torch.cat([pos[:, :1], small.flatten(2).transpose(1, 2)], 1)
        )

    def forward(self, x):
        u = self.patch_embed.proj(x.unsqueeze(2)).flatten(2).transpose(1, 2)
        tokens = (
            torch.cat([self.cls_token.expand(len(x), -1, -1), u], dim=1) + self.position
        )
        z = self.norm(self.blocks(tokens))[:, 1:]
        return z.transpose(1, 2).reshape(len(x), 1024, 3, 3)


def interpolate(tokens, block, r, c):
    # Pixel centers at 7.5, 23.5 and 39.5 for three 16-pixel patches.
    plan = torch.stack([c, r], dim=1)
    p = ((plan + 0.5) / 16 - 0.5).clamp(0, 2)
    u = p.floor().long().clamp(max=1)
    x, y = u[:, 0], u[:, 1]
    a, b = (p - u).split(1, dim=1)
    z = tokens.permute(0, 2, 3, 1).float().contiguous()
    return (1 - b) * ((1 - a) * z[block, y, x] + a * z[block, y, x + 1]) + b * (
        (1 - a) * z[block, y + 1, x] + a * z[block, y + 1, x + 1]
    )


def ridge(features, y, train, valid, target, penalties):
    x = features[train].double()
    label = y[train].double()
    center = x.mean(0)
    scale = x.std(0, correction=0).clamp(min=1e-8)
    base = label.mean()
    x = (x - center) / scale
    gram = x.T @ x / len(x)
    rhs = x.T @ (label - base) / len(x)
    eye = torch.eye(len(gram), dtype=gram.dtype, device=gram.device)
    coef = torch.stack(
        [torch.linalg.solve(gram + alpha * eye, rhs) for alpha in penalties], dim=1
    )
    valid_pred = ((features[valid].double() - center) / scale) @ coef + base
    loss = (valid_pred - y[valid, None]).square().mean(0).sqrt()
    j = int(loss.argmin())
    params = coef[:, j] / scale
    intercept = base - params @ center
    prediction = features[target].double() @ params + intercept
    assert torch.isfinite(prediction).all() and torch.isfinite(loss).all()
    head = torch.cat([intercept[None], params])
    return prediction.cpu().numpy(), loss.cpu().numpy(), head.cpu().numpy()
