# Crop Maker

Turn a **Make Sense COCO export** (frames + bounding boxes) into ready-to-train
data:

- `crops_classifier/<class>/` — one cropped image per box, foldered by class → a
  classifier dataset (e.g. `occupied/`, `vacant/`).
- `crop_yolo_detect/` — a flat YOLO detection dataset (`images/`, `labels/`,
  `data.yaml`).

Boxes are read in the same **EXIF-corrected** orientation Make Sense displays,
so crops and labels line up with what you drew — no separate auto-orient pass.

Self-contained: the only third-party dependency is **Pillow**. Copy this folder
anywhere and point it at any COCO-labelled image folder.

![Crop Maker GUI](docs/gui.png)

## Install

```bash
pip install -r requirements.txt
```

## Use — GUI (Tkinter)

```bash
python gui.py
```

Pick an images folder, optionally a COCO file and output folder, choose what to
build (`both` / `crops` / `yolo`), and click **Run**. Progress prints in the
window. (Tkinter ships with Python — no extra install.)

## Use — CLI

```bash
python crop_maker.py --images ./t12lot --out ./t12lot_out --mode both
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--images` | *(required)* | Folder of source frames. |
| `--coco` | the single `*.json` in `--images` | COCO annotation file. |
| `--out` | `<images>/_crop_maker_out` | Output folder. |
| `--mode` | `both` | `crops`, `yolo`, or `both`. |

## Input format

A COCO JSON as exported by [Make Sense](https://www.makesense.ai/) with:

- `images` — `file_name`, `width`, `height`
- `annotations` — `bbox` as `[x, y, w, h]` in pixels, plus `category_id`
- `categories` — `id`, `name`

Class indices for YOLO are assigned by ascending `category_id` (so `id 1 → 0`,
`id 2 → 1`, …) and the names are written into `data.yaml`.

## Output

```
<out>/
  crops_classifier/
    <class>/ *.jpg            # classifier crops, one per box
  crop_yolo_detect/
    images/  *.jpg            # EXIF-corrected frames
    labels/  *.txt            # "<cls> <cx> <cy> <w> <h>", normalized
    data.yaml
```

The YOLO set is **flat and unsplit**: `data.yaml` points both `train` and `val`
at `images/`. Split into train/val/test yourself when you're ready to train.
Frames with no boxes get an empty `.txt` (valid YOLO background images).

## Notes

- If the COCO file lists an image that isn't in the folder, it's skipped and
  reported at the end.
- If a frame's on-disk size (after EXIF correction) doesn't match the COCO
  `width`/`height`, it's flagged — that usually means the box coordinates won't
  line up for that frame.
- For tilted boxes (Make Sense exports a rotated box as a `segmentation`
  polygon), the classifier crop blackens everything outside the polygon so a
  neighbouring object doesn't bleed into the corners. Boxes tinier than 5 px per
  side are skipped as degenerate.
