"""Crop-maker — turn a makesense COCO export into ready-to-train data.

Given a folder of frames and their COCO annotation file (e.g. a Make Sense
export with bbox annotations), this produces either or both of:

  crops/<class>/         per-class classifier crops (one image per bbox)
  yolo/                   a flat YOLO detection dataset:
      images/            EXIF-corrected frames
      labels/            one "<cls> <cx> <cy> <w> <h>" line per box
      data.yaml

Standalone: the only third-party dependency is Pillow. Copy this folder
anywhere and run it against any COCO-labelled image folder.

CLI:
    python crop_maker.py --images ./t12lot --out ./t12lot_out --mode both

If --coco is omitted, the single *.json in the images folder is used.

Boxes are read in the same EXIF-corrected coordinate space Make Sense shows,
so the crops and YOLO labels line up with what you drew.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps, ImageDraw

IMG_EXTS = {".jpg", ".jpeg", ".png"}
MIN_SIDE = 5          # skip degenerate boxes smaller than this (pixels)


# ── Polygon masking ───────────────────────────────────────
def _seg_points(a):
    """Return the annotation's segmentation as [(x, y), ...] in image space, or
    None. Make Sense exports a tilted box as one flat ring [x1,y1,x2,y2,...];
    COCO also allows a list of rings, so we take the first."""
    seg = a.get("segmentation")
    if not seg:
        return None
    ring = seg[0] if seg and isinstance(seg[0], (list, tuple)) else seg
    if not isinstance(ring, (list, tuple)) or len(ring) < 6 or len(ring) % 2:
        return None
    return [(ring[i], ring[i + 1]) for i in range(0, len(ring), 2)]


def _mask_to_polygon(crop, pts, ox, oy):
    """Blacken everything outside `pts` (image-space coords; the crop's top-left
    corner is at (ox, oy)). Pixels inside the polygon are left untouched — no
    warp, no rotation, just the neighbour bleed in the corners removed."""
    mask = Image.new("L", crop.size, 0)
    shifted = [(px - ox, py - oy) for px, py in pts]
    ImageDraw.Draw(mask).polygon(shifted, fill=255)
    return Image.composite(crop, Image.new("RGB", crop.size, (0, 0, 0)), mask)


# ── COCO loading ──────────────────────────────────────────
def find_coco(images_dir: Path) -> Path:
    """Locate the single COCO json in the images folder, else make the caller pick."""
    jsons = sorted(images_dir.glob("*.json"))
    if len(jsons) == 1:
        return jsons[0]
    if not jsons:
        raise SystemExit(f"No .json found in {images_dir} — pass --coco explicitly.")
    names = ", ".join(j.name for j in jsons)
    raise SystemExit(f"Multiple .json files in {images_dir} ({names}) — pass --coco to choose one.")


def load_coco(coco_path: Path):
    """Return (cats, images, anns_by_img, class_index, class_names).

    class_index maps a COCO category id -> a contiguous YOLO class index,
    ordered by category id (so id 1 -> 0, id 2 -> 1, ...). class_names is the
    matching list of names for data.yaml.
    """
    data = json.loads(Path(coco_path).read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    images = {im["id"]: im for im in data["images"]}

    anns_by_img: dict[int, list] = {}
    for a in data["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)

    ordered = sorted(cats.items())                       # [(cat_id, name), ...]
    class_index = {cid: i for i, (cid, _) in enumerate(ordered)}
    class_names = [name for _, name in ordered]
    return cats, images, anns_by_img, class_index, class_names


def _open_corrected(path: Path) -> Image.Image:
    """Open EXIF-corrected so pixels match the coordinates Make Sense recorded."""
    return ImageOps.exif_transpose(Image.open(path).convert("RGB"))


# ── Processing ────────────────────────────────────────────
def process(images_dir, out_dir, mode="both", coco_path=None, log=print) -> dict:
    """Run the crop and/or YOLO export. `mode` is 'crops', 'yolo', or 'both'.

    Returns a summary dict. `log` is a callable used for progress lines so a GUI
    can capture the same output the CLI prints.
    """
    images_dir = Path(images_dir)
    out_dir = Path(out_dir)
    if not images_dir.is_dir():
        raise SystemExit(f"Images folder not found: {images_dir}")
    coco_path = Path(coco_path) if coco_path else find_coco(images_dir)
    log(f"Using COCO file: {coco_path.name}")

    cats, images, anns_by_img, class_index, class_names = load_coco(coco_path)
    do_crops = mode in ("crops", "both")
    do_yolo = mode in ("yolo", "both")

    # Prepare output trees.
    if do_crops:
        for name in cats.values():
            (out_dir / "crops_classifier" / name).mkdir(parents=True, exist_ok=True)
    if do_yolo:
        (out_dir / "crop_yolo_detect" / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / "crop_yolo_detect" / "labels").mkdir(parents=True, exist_ok=True)

    crop_counts = {name: 0 for name in cats.values()}
    box_counts = {name: 0 for name in cats.values()}
    missing, mismatched = [], []
    n_images = 0

    for img_id, im in images.items():
        fname = im["file_name"]
        path = images_dir / fname
        if not path.exists():
            missing.append(fname)
            continue

        img = _open_corrected(path)
        W, H = img.size
        if (W, H) != (im.get("width"), im.get("height")):
            mismatched.append((fname, (W, H), (im.get("width"), im.get("height"))))
        n_images += 1
        anns = anns_by_img.get(img_id, [])

        # --- classifier crops ---
        if do_crops:
            for a in anns:
                x, y, w, h = a["bbox"]
                x1, y1 = max(0, round(x)), max(0, round(y))
                x2, y2 = min(W, round(x + w)), min(H, round(y + h))
                if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
                    continue
                crop = img.crop((x1, y1, x2, y2))
                # Mask out the tilted-box corners so neighbouring cars don't
                # bleed into the crop (esp. for empty "vacant" spots).
                pts = _seg_points(a)
                if pts:
                    crop = _mask_to_polygon(crop, pts, x1, y1)
                cat = cats[a["category_id"]]
                crop.save(
                    out_dir / "crops_classifier" / cat / f"{Path(fname).stem}_a{a['id']}.jpg",
                    quality=95)
                crop_counts[cat] += 1

        # --- YOLO detection dataset (flat) ---
        if do_yolo:
            out_img = out_dir / "crop_yolo_detect" / "images" / f"{Path(fname).stem}.jpg"
            img.save(out_img, quality=95)          # re-saved EXIF-corrected → matches labels
            lines = []
            for a in anns:
                x, y, w, h = a["bbox"]
                if w <= 0 or h <= 0:
                    continue
                cx, cy = (x + w / 2) / W, (y + h / 2) / H
                nw, nh = w / W, h / H
                cls = class_index[a["category_id"]]
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                box_counts[cats[a["category_id"]]] += 1
            # Empty file for a background frame is valid YOLO and helps the model.
            (out_dir / "crop_yolo_detect" / "labels" / f"{Path(fname).stem}.txt"
             ).write_text("\n".join(lines), encoding="utf-8")

    if do_yolo:
        _write_data_yaml(out_dir / "crop_yolo_detect", class_names)

    # --- report ---
    log(f"\nProcessed {n_images} image(s) from {images_dir}")
    if do_crops:
        log("Classifier crops:")
        for name, n in crop_counts.items():
            log(f"  {name}: {n}")
    if do_yolo:
        log("YOLO boxes:")
        for name, n in box_counts.items():
            log(f"  {name}: {n}")
        log(f"YOLO dataset → {out_dir / 'crop_yolo_detect'}  (data.yaml written)")
    if missing:
        log(f"\n[!] {len(missing)} image(s) named in the COCO file were not found: {missing[:10]}")
    if mismatched:
        log("\n[!] EXIF size mismatch — coords may be off for these frames:")
        for f, got, exp in mismatched[:10]:
            log(f"  {f}: opened {got}, json says {exp}")

    return {
        "images": n_images,
        "crop_counts": crop_counts,
        "box_counts": box_counts,
        "missing": missing,
        "mismatched": mismatched,
        "out_dir": str(out_dir),
    }


def _write_data_yaml(yolo_dir: Path, class_names) -> None:
    """Flat dataset: train and val both point at images/ (no split — split later
    if you want a held-out set)."""
    names_block = "\n".join(f"  {i}: {n}" for i, n in enumerate(class_names))
    text = (
        f"# Ultralytics YOLO dataset — generated by crop_maker (flat, unsplit)\n"
        f"path: {yolo_dir.resolve().as_posix()}\n"
        f"train: images\n"
        f"val: images\n"
        f"names:\n{names_block}\n"
    )
    (yolo_dir / "data.yaml").write_text(text, encoding="utf-8")


# ── CLI ───────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Make classifier crops and/or a YOLO dataset from a COCO export.")
    ap.add_argument("--images", required=True, help="Folder of source frames.")
    ap.add_argument("--coco", default=None, help="COCO json (default: the single *.json in --images).")
    ap.add_argument("--out", default=None, help="Output folder (default: <images>/_crop_maker_out).")
    ap.add_argument("--mode", choices=["crops", "yolo", "both"], default="both")
    args = ap.parse_args()

    images_dir = Path(args.images)
    out_dir = Path(args.out) if args.out else images_dir / "_crop_maker_out"
    process(images_dir, out_dir, mode=args.mode, coco_path=args.coco)


if __name__ == "__main__":
    main()
