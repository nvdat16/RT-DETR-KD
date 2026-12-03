# RT-DETRv2 + DiffKD (Retinexformer teacher) for low-light detection

Port of [DiffKD-Yolo](../../../DiffKD-Yolo) ("Our method 2") with **RT-DETRv2-R18vd** as the student.

```text
                 ┌──────────────────────── Object detection model (RT-DETRv2-R18vd) ───────────────────────┐
 I_low ──────────┤ backbone → S3/S4/S5 → FiLM(1 − L_low) → HybridEncoder → decoder → boxes                │
   │             │                 ▲                                                                       │
   ├──> LCE ─────┼─────── L_low ───┘                                                                       │
   │             └─────────────────────────────────────▲───────────────────────────────────────────────────┘
   │                                                   │ loss_kd (on S3/S4/S5)
   │                L_low ⊕ L_enh  ──────────>  KD-Diffusion(F_s, F_t | cond)
   │                         ▲                         ▲ F_t (hooked teacher features)
   └──> Retinexformer (frozen) ──> I_enh ──> LCE ──> L_enh
```

- **Light condition encoder**: `LCE(I_low)` is the student's own encoder. It FiLM-modulates the backbone outputs and is supervised by `loss_darkness`. The same LCE runs on `I_enh` without gradient.
- **⊕**: `lce_fusion_mode` (default `residual`: `clamp(L_enh − L_low, 0)`).
- **KD-Diffusion**: the DiffKD module from DiffKD-Yolo, conditioned on the ⊕ map. With `darkness_weight`, its feature MSE is weighted by `ΔL`.
- **Inference**: only RT-DETR + LCE + FiLM. The teacher and KD modules are training-only.

## Files

| File | Role |
|---|---|
| `src/zoo/diffkd/rtdetr_lce.py` | `RTDETRLCE` student (registered model) |
| `src/zoo/diffkd/distiller.py` | `DiffKDDistiller`: frozen teacher, hooks, ⊕ fusion, KD-Diffusion losses |
| `src/zoo/diffkd/diffkd.py`, `lce.py`, `retinexformer.py` | copied / ported from DiffKD-Yolo |
| `src/solver/diffkd_solver.py`, `diffkd_engine.py` | `task: detection_diffkd`: optimizer with a KD param group, training step |
| `configs/rtdetrv2_diffkd/rtdetrv2_r18vd_retinexformer_exdark.yml` | DiffKD experiment |
| `configs/rtdetrv2_diffkd/rtdetrv2_r18vd_exdark.yml` | baseline RT-DETRv2-R18vd (no LCE, no KD) |
| `configs/dataset/exdark_detection.yml` | ExDark in COCO format, 12 classes |
| `tools/yolo2coco.py` | YOLO → COCO json converter |

The only upstream change is `DetSolver._train_one_epoch` (an overridable hook) plus the `detection_diffkd` entry in `TASKS`.

## Setup

```bash
cd RT-DETR/rtdetrv2_pytorch
pip install -r requirements.txt          # faster-coco-eval pinned < 1.7 (1.8 breaks CocoEvaluator)

# 1. ExDark: YOLO layout from DiffKD-Yolo/tools/prepare_exdark.py → COCO json
python tools/yolo2coco.py --root /path/to/DiffKD-Yolo/data/exdark
mkdir -p dataset && ln -s /path/to/DiffKD-Yolo/data/exdark dataset/exdark

# 2. Teacher: pretrained/LOL_v2_real.pth (already copied from DiffKD-Yolo/pretrained)
```

## Train / evaluate

```bash
# DiffKD (single GPU)
python tools/train.py -c configs/rtdetrv2_diffkd/rtdetrv2_r18vd_retinexformer_exdark.yml --use-amp --seed 0

# multi-GPU
torchrun --nproc_per_node=4 tools/train.py -c configs/rtdetrv2_diffkd/rtdetrv2_r18vd_retinexformer_exdark.yml --use-amp --seed 0

# start from the COCO-pretrained RT-DETRv2-R18vd (class heads / LCE are skipped by shape / name)
python tools/train.py -c configs/rtdetrv2_diffkd/rtdetrv2_r18vd_retinexformer_exdark.yml --use-amp --seed 0 \
    -t https://github.com/lyuwenyu/storage/releases/download/v0.2/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth

# baseline for comparison
python tools/train.py -c configs/rtdetrv2_diffkd/rtdetrv2_r18vd_exdark.yml --use-amp --seed 0

# evaluation (val split; set val_dataloader.dataset.* to the test split for test numbers)
python tools/train.py -c configs/rtdetrv2_diffkd/rtdetrv2_r18vd_retinexformer_exdark.yml -r output/rtdetrv2_r18vd_retinexformer_exdark/best.pth --test-only
```

Override any entry with `-u`, e.g. `-u distill.loss_weight=0.5 distill.lce_fusion_mode=concat epoches=100`.

## Logged losses

`loss_darkness` is the LCE supervision. `loss_kd` is the sum over layers of `weight × (MSE(refined F_s, F_t) + DDIM noise loss)`, scaled by `distill.loss_weight`.
RT-DETR losses are means (not batch sums as in Ultralytics), so `loss_weight` / `lce_loss_weight` default to 1.0 instead of DiffKD-Yolo's 0.1 / batch-scaled values. Tune them if `loss_kd` dominates.
