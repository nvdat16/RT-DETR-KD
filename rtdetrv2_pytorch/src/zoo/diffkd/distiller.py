"""DiffKD distiller: frozen low-light enhancement teacher (Retinexformer) → RT-DETR student.

Implements the right / bottom part of the diagram ("Our method 2"):

    I_low ──> Retinexformer (frozen) ──> I_enh ──> LCE (student's, no grad) ──> L_enh ─┐
      │             └─ hooked features F_t                                            ⊕ ──> cond
      └──> student LCE ──> L_low ─────────────────────────────────────────────────────┘
    student features F_s ── KD-Diffusion(F_s, F_t | cond) ──> loss_kd

Ported from DiffKD-Yolo (engine/distill.py and the KD part of engine/trainer.py).
"""

import torch
import torch.nn.functional as F
from torch import nn

from .diffkd import DiffKD
from .lce import FUSION_CHANNELS, fuse_light_conditions
from .retinexformer import RetinexFormer


__all__ = ['DiffKDDistiller', 'build_teacher', 'load_teacher_weights']


TEACHERS = {
    'retinexformer': RetinexFormer,
}


def build_teacher(type: str, **kwargs):
    if type not in TEACHERS:
        raise KeyError(f"Unknown teacher '{type}'. Available: {list(TEACHERS)}")
    return TEACHERS[type](**kwargs)


def load_teacher_weights(model: nn.Module, path: str):
    """Load BasicSR (``params`` / ``params_ema``), ``state_dict`` / ``model`` or raw state-dict checkpoints."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(ckpt, dict):
        for key in ('params', 'params_ema', 'state_dict', 'model'):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    model.load_state_dict(ckpt, strict=True)
    return model


def _first_tensor(out):
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (list, tuple)):
        for item in out:
            feat = _first_tensor(item)
            if feat is not None:
                return feat
    if isinstance(out, dict):
        for item in out.values():
            feat = _first_tensor(item)
            if feat is not None:
                return feat
    return None


class DiffKDDistiller(nn.Module):
    """Owns the frozen teacher and the trainable KD-Diffusion modules (one per distilled layer).

    Args:
        student: the (unwrapped) RTDETRLCE student, used to read channels and to run its LCE on I_enh.
        teacher: dict with ``type``, ``checkpoint``, ``args`` and optional ``input_size``.
        layers: list of ``{teacher: <module name>, student: <index in kd_feats>, weight, teacher_channels?}``.
        loss_weight: global weight of the KD loss.
        lce_guidance: feed LCE(I_low) ⊕ LCE(I_enh) as condition into KD-Diffusion.
        lce_fusion_mode: ⊕ operator, see ``fuse_light_conditions``.
        darkness_weight: weight the feature MSE by the residual map Delta_L = clamp(L_enh - L_low, 0).
        args: extra DiffKD constructor arguments (inference_steps, num_train_timesteps, use_ae, ae_channels, ...).
    """

    def __init__(self, student: nn.Module, teacher: dict, layers: list, loss_weight: float = 1.0,
                 lce_guidance: bool = True, lce_fusion_mode: str = 'residual', darkness_weight: bool = True,
                 args: dict = None):
        super().__init__()
        # plain reference (not a submodule): the student is optimized / saved / wrapped by the solver
        self.__dict__['_student'] = student
        self.loss_weight = loss_weight
        self.teacher_input_size = teacher.get('input_size')
        self.lce_fusion_mode = lce_fusion_mode

        has_lce = getattr(student, 'use_lce', False)
        self.lce_guidance = lce_guidance and has_lce
        self.darkness_weight = darkness_weight and has_lce
        if (lce_guidance or darkness_weight) and not has_lce:
            print('[DiffKD] student has no LCE: lce_guidance / darkness_weight are disabled')

        # ---- frozen teacher
        self.teacher = build_teacher(teacher['type'], **(teacher.get('args') or {}))
        if teacher.get('checkpoint'):
            load_teacher_weights(self.teacher, teacher['checkpoint'])
            print(f"[DiffKD] loaded teacher '{teacher['type']}' from {teacher['checkpoint']}")
        else:
            print(f"[DiffKD] WARNING: teacher '{teacher['type']}' has no checkpoint (random weights)")
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

        # ---- hooks on the teacher layers
        self.teacher_names = [layer['teacher'] for layer in layers]
        self.student_idx = [int(layer['student']) for layer in layers]
        self.layer_weights = [float(layer.get('weight', 1.0)) for layer in layers]
        named = dict(self.teacher.named_modules())
        self._teacher_feats = {}
        for i, name in enumerate(self.teacher_names):
            if name not in named:
                raise RuntimeError(f"[DiffKD] teacher module '{name}' not found. First modules: {list(named)[:30]}")
            named[name].register_forward_hook(self._make_hook(i))

        # ---- channels
        teacher_channels = self._infer_teacher_channels(layers)
        student_channels = [student.backbone.out_channels[i] for i in self.student_idx]

        # ---- KD-Diffusion modules
        kd_args = dict(args or {})
        if self.lce_guidance:
            kd_args.setdefault('cond_channels', FUSION_CHANNELS[lce_fusion_mode])
        self.kd_modules = nn.ModuleList()
        for s_ch, t_ch in zip(student_channels, teacher_channels):
            layer_args = dict(kd_args)
            use_ae = layer_args.pop('use_ae', t_ch > s_ch)
            self.kd_modules.append(DiffKD(student_channels=s_ch, teacher_channels=t_ch, use_ae=use_ae, **layer_args))

        for name, i, s_ch, t_ch, w in zip(self.teacher_names, self.student_idx, student_channels,
                                         teacher_channels, self.layer_weights):
            print(f'[DiffKD] teacher {name} ({t_ch} ch) <- student kd_feats[{i}] ({s_ch} ch), weight {w}')

    def _make_hook(self, idx):
        def hook(module, inp, out):
            feat = _first_tensor(out)
            if feat is not None:
                self._teacher_feats[idx] = feat.detach()
        return hook

    @torch.no_grad()
    def _infer_teacher_channels(self, layers):
        self.teacher_forward(torch.zeros(1, 3, 64, 64))
        channels = []
        for i, layer in enumerate(layers):
            if layer.get('teacher_channels') is not None:
                channels.append(int(layer['teacher_channels']))
            else:
                channels.append(self._teacher_feats[i].shape[1])
        self._teacher_feats.clear()
        return channels

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()  # the teacher always stays in eval mode
        return self

    @torch.no_grad()
    def teacher_forward(self, images):
        x = images.float()
        if self.teacher_input_size:
            size = self.teacher_input_size
            size = (size, size) if isinstance(size, int) else tuple(size)
            x = F.interpolate(x, size=size, mode='bilinear', align_corners=False, antialias=True)
        enhanced = self.teacher(x)
        if isinstance(enhanced, (tuple, list)):
            enhanced = enhanced[0]
        return enhanced.clamp(0, 1)

    def forward(self, images, student_feats, illumination=None):
        """Returns ``{'loss_kd': ...}``.

        images: the batch fed to the student (RGB in [0, 1]).
        student_feats: ``outputs['kd_feats']`` of the student.
        illumination: ``outputs['lce_illumination']`` = L_low of the student.
        """
        # fp32 outside AMP: the KD convs are unbounded by BN and fp16 may overflow (same as DiffKD-Yolo)
        with torch.autocast(device_type=images.device.type, enabled=False):
            self._teacher_feats.clear()
            enhanced = self.teacher_forward(images)
            teacher_feats = [self._teacher_feats[i] for i in range(len(self.teacher_names))]
            self._teacher_feats.clear()

            cond, darkness = None, None
            if illumination is not None and (self.lce_guidance or self.darkness_weight):
                l_low = illumination.detach().float()
                with torch.no_grad():
                    # the student's own LCE on the enhanced image (no gradient)
                    l_enh = self._student.compute_illumination(enhanced).float()
                fused, delta = fuse_light_conditions(l_low, l_enh, mode=self.lce_fusion_mode)
                cond = fused if self.lce_guidance else None
                darkness = delta if self.darkness_weight else None

            total = images.new_zeros((), dtype=torch.float32)
            for k, (idx, t) in enumerate(zip(self.student_idx, teacher_feats)):
                s = student_feats[idx].float()
                t = t.float()
                if s.shape[2:] != t.shape[2:]:
                    # antialias avoids aliasing when the teacher map is downsampled (e.g. 4x)
                    t = F.interpolate(t, size=s.shape[2:], mode='bilinear', align_corners=False, antialias=True)

                weight = None
                if darkness is not None:
                    weight = F.adaptive_avg_pool2d(darkness, s.shape[2:])
                    weight = weight / (weight.mean() + 1e-6)  # mean weight 1 keeps the KD loss scale

                _, _, kd_loss, ae_loss = self.kd_modules[k](s, t, weight=weight, cond=cond)
                loss = self.layer_weights[k] * kd_loss
                if ae_loss is not None:
                    loss = loss + ae_loss
                if not torch.isfinite(loss):
                    print(f'[DiffKD] layer {k}: non-finite KD loss -> 0')
                    loss = torch.zeros_like(loss)
                total = total + loss

        return {'loss_kd': total * self.loss_weight}

    def kd_parameters(self):
        return [p for p in self.kd_modules.parameters() if p.requires_grad]

    def state_dict(self, *args, **kwargs):
        # the teacher is frozen and reloaded from its checkpoint: keep only the trainable KD modules
        state = super().state_dict(*args, **kwargs)
        return type(state)((k, v) for k, v in state.items() if not k.startswith('teacher.'))

    def load_state_dict(self, state_dict, strict: bool = True):
        missing, unexpected = super().load_state_dict(state_dict, strict=False)
        missing = [k for k in missing if not k.startswith('teacher.')]
        if strict and (missing or unexpected):
            raise RuntimeError(f'[DiffKD] load_state_dict: missing={missing}, unexpected={unexpected}')
        return missing, unexpected
