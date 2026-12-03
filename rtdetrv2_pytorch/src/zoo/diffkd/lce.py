"""Light Condition Encoder (LCE) and light-condition fusion.

Ported from DiffKD-Yolo/models/modules/lce.py. The Ultralytics-specific wrappers (LCEStem,
LightConditionedLayer, attach_lce) are replaced by ``RTDETRLCE`` (rtdetr_lce.py), which calls these
modules directly inside the RT-DETR forward.
"""

import torch
import torch.nn.functional as F
from torch import nn


__all__ = ['LightConditionEncoder', 'LightModulation', 'darkness_loss', 'fuse_light_conditions', 'FUSION_CHANNELS']


class LightConditionEncoder(nn.Module):
    """Predict an illumination map ``L`` in the range [0, 1] from an RGB image in [0, 1]."""

    def __init__(self, in_channels=3, hidden_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, a=1.0)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, images):
        return self.encoder(images)


class LightModulation(nn.Module):
    """FiLM conditioning of a feature map on darkness ``D = 1 - L``: ``x * (1 + gamma) + beta``."""

    def __init__(self, channels, hidden_dim=16):
        super().__init__()
        self.film = nn.Sequential(
            nn.Conv2d(1, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 2 * channels, kernel_size=1),
        )
        # Identity at init, so a pretrained detector is unchanged at the start of training.
        nn.init.constant_(self.film[-1].weight, 0)
        nn.init.constant_(self.film[-1].bias, 0)

    def forward(self, x, illumination):
        darkness = 1.0 - F.adaptive_avg_pool2d(illumination, x.shape[-2:]).to(x.dtype)
        gamma, beta = self.film(darkness).chunk(2, dim=1)
        return x * (1 + gamma) + beta


def darkness_loss(illumination, images):
    """Salience-DETR ``loss_darkness``: L1(D, 1 - Y) = L1(L, Y), Y = Rec.601 luminance of the RGB input in [0, 1]."""
    luminance = 0.299 * images[:, 0:1] + 0.587 * images[:, 1:2] + 0.114 * images[:, 2:3]
    target = F.adaptive_avg_pool2d(luminance, illumination.shape[-2:])
    return F.l1_loss(illumination.float(), target.float())


# Number of channels of the condition tensor produced by each fusion mode
FUSION_CHANNELS = {'residual': 1, 'add': 1, 'diff': 1, 'concat': 2, 'both': 3}


def fuse_light_conditions(l_low: torch.Tensor, l_enh: torch.Tensor, mode: str = 'residual'):
    """Fusion operator ⨁ between the illumination maps of the low-light image and of the enhanced image.

    Args:
        l_low: (B, 1, H1, W1) illumination map of the low-light input in [0, 1].
        l_enh: (B, 1, H2, W2) illumination map of the enhanced image in [0, 1].
        mode:
            - 'residual' (default): clamp(L_enh - L_low, min=0), 1 channel.
            - 'add': L_low + L_enh, 1 channel.
            - 'concat': [L_low, L_enh], 2 channels.
            - 'diff': |L_enh - L_low|, 1 channel.
            - 'both': [L_low, L_enh, delta], 3 channels.

    Returns:
        cond: (B, C_cond, H1, W1) light condition tensor for KD-Diffusion.
        weight: (B, 1, H1, W1) residual map Delta_L, usable as spatial weight of the KD MSE.
    """
    l_enh = l_enh.to(dtype=l_low.dtype, device=l_low.device)
    if l_enh.shape[2:] != l_low.shape[2:]:
        l_enh = F.interpolate(l_enh, size=l_low.shape[2:], mode='bilinear', align_corners=False)

    delta = torch.clamp(l_enh - l_low, min=0.0)

    if mode == 'residual':
        cond = delta
    elif mode == 'add':
        cond = l_low + l_enh
    elif mode == 'concat':
        cond = torch.cat([l_low, l_enh], dim=1)
    elif mode == 'diff':
        cond = torch.abs(l_enh - l_low)
    elif mode == 'both':
        cond = torch.cat([l_low, l_enh, delta], dim=1)
    else:
        raise ValueError(f"Unknown fusion mode '{mode}', expected one of {list(FUSION_CHANNELS)}")

    return cond, delta
