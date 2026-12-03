"""Detection solver with DiffKD: RTDETRLCE student, frozen Retinexformer teacher.

Selected with ``task: detection_diffkd``; settings come from the ``distill`` section of the config
(see configs/rtdetrv2_diffkd/). Validation, checkpoints and ``--test-only`` work as in DetSolver; the
checkpoint additionally stores the KD-Diffusion modules under ``distiller`` (the teacher is not saved).
"""

import copy

from ..core import create
from ..misc import dist_utils
from ..zoo.diffkd.distiller import DiffKDDistiller

from .det_solver import DetSolver
from .diffkd_engine import train_one_epoch_kd


class DiffKDDetSolver(DetSolver):

    def train(self, ):
        cfg = self.cfg
        self._setup()

        distill_cfg = copy.deepcopy(cfg.yaml_cfg.get('distill') or {})
        if 'teacher' not in distill_cfg or not distill_cfg.get('layers'):
            raise ValueError("task 'detection_diffkd' needs `distill.teacher` and `distill.layers` in the config")
        self.lce_loss_weight = distill_cfg.pop('lce_loss_weight', 1.0)
        kd_group = distill_cfg.pop('optimizer', None) or {}  # e.g. {lr: 0.0001, weight_decay: 0.0001}

        student = dist_utils.de_parallel(self.model)
        distiller = DiffKDDistiller(student=student, **distill_cfg).to(self.device)
        self.distiller = dist_utils.warp_model(distiller, sync_bn=cfg.sync_bn,
                                               find_unused_parameters=cfg.find_unused_parameters)

        # Optimizer = student param groups (from the config) + one group for the KD-Diffusion modules.
        # Built before the schedulers so that the warmup / LR schedule also covers the KD group.
        params = cfg.get_optim_params(cfg.yaml_cfg['optimizer'], student)
        params = list(params) if isinstance(params, list) else [{'params': list(params)}]
        params.append({'params': distiller.kd_parameters(), **kd_group})
        cfg._optimizer = create('optimizer', cfg.global_cfg, params=params)

        self.optimizer = cfg.optimizer
        self.lr_scheduler = cfg.lr_scheduler
        self.lr_warmup_scheduler = cfg.lr_warmup_scheduler

        self.train_dataloader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=cfg.train_dataloader.shuffle)
        self.val_dataloader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=cfg.val_dataloader.shuffle)

        self.evaluator = cfg.evaluator

        if cfg.resume:
            print(f'Resume checkpoint from {cfg.resume}')
            self.load_resume_state(cfg.resume)

    def _train_one_epoch(self, *args, **kwargs):
        return train_one_epoch_kd(*args, distiller=self.distiller, lce_loss_weight=self.lce_loss_weight, **kwargs)
