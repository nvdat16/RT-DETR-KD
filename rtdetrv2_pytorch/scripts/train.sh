#!/usr/bin/env bash
# Train RT-DETRv2-R18vd + DiffKD. Edit the variables below (or set them on the command line), e.g.
#   bash scripts/train.sh
#   DATA=/data/darkface NUM_CLASSES=1 OUTPUT=output/darkface_diffkd bash scripts/train.sh
#   bash scripts/train.sh distill.loss_weight=0.5 epoches=100        # extra config overrides
#
# DATA layout: images/{train,val}/ + annotations/instances_{train,val}.json (tools/yolo2coco.py)
# Multi-GPU: replace "python" by "torchrun --nproc_per_node=4" and set CUDA_VISIBLE_DEVICES=0,1,2,3

DATA=${DATA:-dataset/exdark}
NUM_CLASSES=${NUM_CLASSES:-12}
CONFIG=${CONFIG:-configs/rtdetrv2_diffkd/rtdetrv2_r18vd_retinexformer.yml}   # baseline: rtdetrv2_r18vd_baseline.yml
OUTPUT=${OUTPUT:-output/exdark_diffkd}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python tools/train.py \
    -c $CONFIG \
    -t https://github.com/lyuwenyu/storage/releases/download/v0.2/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth \
    --use-amp --seed 0 \
    --output-dir $OUTPUT \
    -u num_classes=$NUM_CLASSES \
       train_dataloader.dataset.img_folder=$DATA/images/train \
       train_dataloader.dataset.ann_file=$DATA/annotations/instances_train.json \
       val_dataloader.dataset.img_folder=$DATA/images/val \
       val_dataloader.dataset.ann_file=$DATA/annotations/instances_val.json \
       "$@"
