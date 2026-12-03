"""Training step of RT-DETR + LCE + DiffKD (Retinexformer teacher).

Same as ``det_engine.train_one_epoch`` plus:
    loss_darkness: L1(LCE(I_low), luminance(I_low))                      (student LCE supervision)
    loss_kd:       KD-Diffusion(F_s, F_t | LCE(I_low) ⊕ LCE(I_enh))       (DiffKDDistiller)
"""

import sys
import math
from typing import Iterable

import torch
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp.grad_scaler import GradScaler

from ..optim import ModelEMA, Warmup
from ..misc import MetricLogger, SmoothedValue, dist_utils
from ..zoo.diffkd.lce import darkness_loss


def train_one_epoch_kd(model: torch.nn.Module, criterion: torch.nn.Module,
                       data_loader: Iterable, optimizer: torch.optim.Optimizer,
                       device: torch.device, epoch: int, max_norm: float = 0, **kwargs):
    distiller: torch.nn.Module = kwargs['distiller']
    lce_loss_weight: float = kwargs.get('lce_loss_weight', 1.0)

    model.train()
    criterion.train()
    distiller.train()  # the teacher inside stays in eval mode
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)

    print_freq = kwargs.get('print_freq', 10)
    writer: SummaryWriter = kwargs.get('writer', None)

    ema: ModelEMA = kwargs.get('ema', None)
    scaler: GradScaler = kwargs.get('scaler', None)
    lr_warmup_scheduler: Warmup = kwargs.get('lr_warmup_scheduler', None)

    kd_params = [p for p in distiller.parameters() if p.requires_grad]

    for i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        global_step = epoch * len(data_loader) + i
        metas = dict(epoch=epoch, step=i, global_step=global_step)

        with torch.autocast(device_type=device.type, cache_enabled=True, enabled=scaler is not None):
            outputs = model(samples, targets=targets)

        # extra student outputs, not consumed by the RT-DETR criterion
        kd_feats = outputs.pop('kd_feats')
        illumination = outputs.pop('lce_illumination', None)

        with torch.autocast(device_type=device.type, enabled=False):
            loss_dict = criterion(outputs, targets, **metas)
            if illumination is not None and lce_loss_weight > 0:
                loss_dict['loss_darkness'] = lce_loss_weight * darkness_loss(illumination, samples)
            loss_dict.update(distiller(samples, kd_feats, illumination))

        loss = sum(loss_dict.values())

        if scaler is not None:
            scaler.scale(loss).backward()
            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                torch.nn.utils.clip_grad_norm_(kd_params, max_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        else:
            optimizer.zero_grad()
            loss.backward()
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                torch.nn.utils.clip_grad_norm_(kd_params, max_norm)
            optimizer.step()

        # ema (student only)
        if ema is not None:
            ema.update(model)

        if lr_warmup_scheduler is not None:
            lr_warmup_scheduler.step()

        loss_dict_reduced = dist_utils.reduce_dict(loss_dict)
        loss_value = sum(loss_dict_reduced.values())

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        metric_logger.update(loss=loss_value, **loss_dict_reduced)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if writer and dist_utils.is_main_process():
            writer.add_scalar('Loss/total', loss_value.item(), global_step)
            for j, pg in enumerate(optimizer.param_groups):
                writer.add_scalar(f'Lr/pg_{j}', pg['lr'], global_step)
            for k, v in loss_dict_reduced.items():
                writer.add_scalar(f'Loss/{k}', v.item(), global_step)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
