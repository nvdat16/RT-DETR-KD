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
| `configs/rtdetrv2_diffkd/rtdetrv2_r18vd_retinexformer.yml` | DiffKD method config (dataset-agnostic) |
| `configs/rtdetrv2_diffkd/rtdetrv2_r18vd_baseline.yml` | baseline RT-DETRv2-R18vd (no LCE, no KD) |
| `configs/dataset/exdark_detection.yml` | default dataset (ExDark, 12 classes), overridden by `scripts/train.sh` |
| `scripts/train.sh`, `scripts/test.sh` | train / test commands (dataset / config / checkpoint as variables) |
| `tools/yolo2coco.py` | YOLO → COCO json converter |

The only upstream change is `DetSolver._train_one_epoch` (an overridable hook) plus the `detection_diffkd` entry in `TASKS`.

## Training on a GPU server

### 1. Environment

```bash
git clone https://github.com/nvdat16/RT-DETR-KD.git
cd RT-DETR-KD/rtdetrv2_pytorch

conda create -n rtdetr-kd python=3.10 -y && conda activate rtdetr-kd
# PyTorch matching the server's CUDA (check with nvidia-smi), e.g. CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt     # faster-coco-eval pinned < 1.7 (1.8 breaks CocoEvaluator)
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"

# Retinexformer teacher (*.pth files are not in git)
mkdir -p pretrained && cp /path/to/DiffKD-Yolo/pretrained/LOL_v2_real.pth pretrained/
```

The server needs internet access for the ImageNet backbone and the COCO checkpoint (`PRETRAIN=coco`).

### 2. Dataset

Any dataset in COCO layout works. Category ids must be 0-based class indices.

```text
<DATA>/images/{train,val}/*.jpg
<DATA>/annotations/instances_{train,val}.json
```

For a YOLO-format dataset (`data.yaml`, `images/<split>`, `labels/<split>`), the json files are created in place with:

```bash
python tools/yolo2coco.py --root /data/exdark
```

### 3. Train

[`scripts/train.sh`](scripts/train.sh) is a single `python tools/train.py` call, run from `rtdetrv2_pytorch/`, for example inside tmux.
Set `DATA`, `NUM_CLASSES`, `CONFIG` and `OUTPUT` in the script or on the command line. Extra arguments are config overrides.

```bash
tmux new -s kd

bash scripts/train.sh                                                        # ExDark (dataset/exdark, 12 classes)
DATA=/data/exdark OUTPUT=output/exdark_diffkd bash scripts/train.sh
DATA=/data/darkface NUM_CLASSES=1 OUTPUT=output/darkface_diffkd bash scripts/train.sh
CONFIG=configs/rtdetrv2_diffkd/rtdetrv2_r18vd_baseline.yml OUTPUT=output/exdark_baseline bash scripts/train.sh
CUDA_VISIBLE_DEVICES=1 bash scripts/train.sh distill.loss_weight=0.5 epoches=100
```

For multi-GPU training, replace `python` with `torchrun --nproc_per_node=4` in the script and set `CUDA_VISIBLE_DEVICES=0,1,2,3`.
To resume, replace `-t <coco ckpt>` with `-r <OUTPUT>/last.pth`.

Each run writes `best.pth`, `last.pth`, `log.txt` (per-epoch stats) and `summary/` (tensorboard) to `OUTPUT`.

### 4. Test

[`scripts/test.sh`](scripts/test.sh) evaluates a checkpoint (COCO mAP, EMA weights) on a split. `CONFIG` and `NUM_CLASSES` must be
the ones used for training. Results go to `<checkpoint dir>/test_<SPLIT>/`.

```bash
bash scripts/test.sh                                                         # output/exdark_diffkd/best.pth on dataset/exdark test
CHECKPOINT=output/exdark_baseline/best.pth CONFIG=configs/rtdetrv2_diffkd/rtdetrv2_r18vd_baseline.yml bash scripts/test.sh
DATA=/data/darkface NUM_CLASSES=1 SPLIT=val CHECKPOINT=output/darkface_diffkd/best.pth bash scripts/test.sh
```

## Logged losses

`loss_darkness` is the LCE supervision. `loss_kd` is the sum over layers of `weight × (MSE(refined F_s, F_t) + DDIM noise loss)`, scaled by `distill.loss_weight`.
RT-DETR losses are means (not batch sums as in Ultralytics), so `loss_weight` / `lce_loss_weight` default to 1.0 instead of DiffKD-Yolo's 0.1 / batch-scaled values. Tune them if `loss_kd` dominates.
