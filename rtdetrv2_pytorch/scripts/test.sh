#!/usr/bin/env bash
# Evaluate a trained checkpoint (COCO mAP; uses the EMA weights saved in the checkpoint). Edit the variables
# below (or set them on the command line), e.g.
#   bash scripts/test.sh
#   CHECKPOINT=output/exdark_baseline/best.pth CONFIG=configs/rtdetrv2_diffkd/rtdetrv2_r18vd_baseline.yml bash scripts/test.sh
#   DATA=/data/darkface NUM_CLASSES=1 SPLIT=val CHECKPOINT=output/darkface_diffkd/best.pth bash scripts/test.sh
#
# DATA layout: images/<SPLIT>/ + annotations/instances_<SPLIT>.json (tools/yolo2coco.py)
# CONFIG and NUM_CLASSES must be the ones used for training.

DATA=${DATA:-dataset/exdark}
SPLIT=${SPLIT:-test}
NUM_CLASSES=${NUM_CLASSES:-12}
CONFIG=${CONFIG:-configs/rtdetrv2_diffkd/rtdetrv2_r18vd_retinexformer.yml}   # baseline: rtdetrv2_r18vd_baseline.yml
CHECKPOINT=${CHECKPOINT:-output/exdark_diffkd/best.pth}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python tools/train.py \
    -c $CONFIG \
    -r $CHECKPOINT \
    --test-only \
    --output-dir $(dirname $CHECKPOINT)/test_$SPLIT \
    -u num_classes=$NUM_CLASSES \
       val_dataloader.dataset.img_folder=$DATA/images/$SPLIT \
       val_dataloader.dataset.ann_file=$DATA/annotations/instances_$SPLIT.json \
       "$@"
