"""Convert a YOLO-format dataset (e.g. ExDark from DiffKD-Yolo/tools/prepare_exdark.py) to COCO json.

Expected layout (Ultralytics):
    <root>/data.yaml                     names: {0: Bicycle, ...} or [Bicycle, ...]
    <root>/images/{train,val,test}/*.jpg
    <root>/labels/{train,val,test}/*.txt  "cls cx cy w h" normalized

Output: <root>/annotations/instances_{split}.json (images are not copied: img_folder = <root>/images/<split>).
Category ids are the YOLO class ids (0-based), so the RT-DETR config uses
``num_classes: <nc>`` and ``remap_mscoco_category: False``. Image / annotation ids start at 1
(annotation id 0 is the "unmatched" sentinel of COCOeval).

    python tools/yolo2coco.py --root ../../../DiffKD-Yolo/data/exdark
"""

import argparse
import json
from pathlib import Path

import yaml
from PIL import Image

IMG_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def load_names(root: Path):
    cfg = yaml.safe_load((root / 'data.yaml').read_text())
    names = cfg['names']
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    return list(names)


def convert_split(root: Path, split: str, names, out_dir: Path):
    img_dir, lbl_dir = root / 'images' / split, root / 'labels' / split
    if not img_dir.is_dir():
        print(f'[skip] {img_dir} not found')
        return None

    images, annotations = [], []
    ann_id = 1
    for img_id, img_path in enumerate(sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_SUFFIXES), 1):
        # raw raster size (no EXIF transpose), as loaded by RT-DETR's CocoDetection
        with Image.open(img_path) as im:
            width, height = im.size
        images.append({'id': img_id, 'file_name': img_path.name, 'width': width, 'height': height})

        lbl_path = lbl_dir / f'{img_path.stem}.txt'
        if not lbl_path.exists():
            continue
        for row, line in enumerate(lbl_path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f'{lbl_path}:{row}: expected "cls cx cy w h", got {line!r}')
            cls = int(fields[0])
            if not 0 <= cls < len(names):
                raise ValueError(f'{lbl_path}:{row}: class {cls} outside [0, {len(names)})')
            cx, cy, w, h = map(float, fields[1:])
            x1 = max(0.0, (cx - w / 2) * width)
            y1 = max(0.0, (cy - h / 2) * height)
            x2 = min(float(width), (cx + w / 2) * width)
            y2 = min(float(height), (cy + h / 2) * height)
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0:
                print(f'[warn] degenerate box skipped: {lbl_path}:{row}')
                continue
            annotations.append({
                'id': ann_id, 'image_id': img_id, 'category_id': cls,
                'bbox': [round(x1, 3), round(y1, 3), round(bw, 3), round(bh, 3)],
                'area': round(bw * bh, 3), 'iscrowd': 0,
            })
            ann_id += 1

    coco = {
        'info': {'description': f'{root.name} {split} (converted from YOLO format)'},
        'images': images,
        'annotations': annotations,
        'categories': [{'id': i, 'name': n, 'supercategory': 'object'} for i, n in enumerate(names)],
    }
    out = out_dir / f'instances_{split}.json'
    out.write_text(json.dumps(coco))
    print(f'[{split}] {len(images)} images, {len(annotations)} boxes -> {out}')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True, help='YOLO dataset root (contains data.yaml)')
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    parser.add_argument('--out', type=Path, default=None, help='output dir (default: <root>/annotations)')
    args = parser.parse_args()

    root = args.root.resolve()
    names = load_names(root)
    out_dir = (args.out or root / 'annotations').resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'{len(names)} classes: {names}')
    for split in args.splits:
        convert_split(root, split, names, out_dir)


if __name__ == '__main__':
    main()
