"""RT-DETR student with a Light Condition Encoder (the "Object detection model" box of the diagram).

    image ─┬─> backbone ─> [S3, S4, S5] ─> FiLM(D = 1 - L) ─> HybridEncoder ─> decoder ─> detections
           └─> avg_pool(downsample) ─> LCE ─> L_low ───┘

In training mode the model also returns, next to the usual decoder outputs:
    'lce_illumination': L_low, (B, 1, H / downsample, W / downsample)
    'kd_feats':         the (modulated) backbone features [S3, S4, S5] distilled by KD-Diffusion
The DiffKD solver pops both keys before the RT-DETR criterion. In eval / deploy mode the outputs are
exactly those of RTDETR, so the postprocessor, evaluation and ONNX export are unchanged.
"""

import torch.nn.functional as F
from torch import nn

from ...core import register
from .lce import LightConditionEncoder, LightModulation


__all__ = ['RTDETRLCE']


@register()
class RTDETRLCE(nn.Module):
    __inject__ = ['backbone', 'encoder', 'decoder', ]

    def __init__(self,
        backbone: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        use_lce: bool = True,
        lce_hidden_dim: int = 32,
        modulation_dim: int = 16,
        lce_downsample: int = 4,
        modulate_idx: list = [0, 1, 2],
    ):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.encoder = encoder

        self.use_lce = use_lce
        self.lce_downsample = lce_downsample
        self.modulate_idx = list(modulate_idx) if use_lce else []
        if use_lce:
            # NOTE names must not contain 'backbone' / 'norm' / 'bn': they would fall into the
            # backbone / no-weight-decay param groups of the RT-DETR optimizer config.
            self.lce = LightConditionEncoder(hidden_dim=lce_hidden_dim)
            channels = backbone.out_channels
            self.light_modulations = nn.ModuleDict({
                str(i): LightModulation(channels[i], modulation_dim) for i in self.modulate_idx
            })

    def compute_illumination(self, images):
        """LCE on the image avg-pooled by ``lce_downsample`` (also used on the enhanced image by the distiller)."""
        if self.lce_downsample > 1 and min(images.shape[-2:]) >= self.lce_downsample:
            images = F.avg_pool2d(images, self.lce_downsample)
        return self.lce(images)

    def forward(self, x, targets=None):
        feats = self.backbone(x)

        illumination = None
        if self.use_lce:
            illumination = self.compute_illumination(x)
            feats = [
                self.light_modulations[str(i)](f, illumination) if str(i) in self.light_modulations else f
                for i, f in enumerate(feats)
            ]

        out = self.decoder(self.encoder(feats), targets)

        if self.training:
            out['kd_feats'] = feats
            if illumination is not None:
                out['lce_illumination'] = illumination
        return out

    def deploy(self, ):
        self.eval()
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self
