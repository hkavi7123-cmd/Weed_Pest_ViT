import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter

from PIL import Image

# Project folder paths
PROJECT = Path(__file__).resolve().parent.parent

BASE = (
    PROJECT
    / "data"
    / "raw"
    / "pest"
    / "extracted"
    / "dataset"
    / "Detection"
    / "VOC2007"
)

IMAGE_DIR = BASE / "JPEGImages" / "JPEGImages"
ANNOTATION_DIR = BASE / "Annotations" / "Annotations"
SPLIT_DIR = BASE / "ImageSets" / "Main"
OUTPUT_DIR = PROJECT / "data" / "processed" / "pest"

SEED = 42
random.seed(SEED)


def read_annotations(xml_path):
    """Read normal XML files and attempt recovery for malformed files."""
    try:
        root = ET.parse(xml_path).getroot()
        return [root]
    except ET.ParseError:
        try:
            text = xml_path.read_text(encoding="utf-8", errors="ignore")
            blocks = re.findall(
                r"<annotation\b[^>]*>.*?</annotation\s*>",
                text,
                flags=re.DOTALL,
            )
            roots = []
            for block in blocks:
                try:
                    roots.append(ET.fromstring(block))
                except ET.ParseError:
                    continue
            return roots
        except OSError:
            return []


def load_ids(filename):
    path = SPLIT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")

    return [
        line.strip().split()[0]
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip()
    ]


def find_images():
    supported = {".jpg", ".jpeg", ".png", ".bmp"}
    images = {}

    for path in IMAGE_DIR.iterdir():
        if path.is_file() and path.suffix.lower() in supported:
            images[path.stem] = path

    return images


def main():
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")

    if not ANNOTATION_DIR.is_dir():
        raise FileNotFoundError(
            f"Annotation folder not found: {ANNOTATION_DIR}"
        )

    trainval_ids = load_ids("trainval.txt")
    test_ids = load_ids("test.txt")

    # Split trainval at image level to avoid data leakage.
    random.shuffle(trainval_ids)
    val_count = max(1, round(len(trainval_ids) * 0.15))

    val_ids = set(trainval_ids[:val_count])
    train_ids = set(trainval_ids[val_count:])
    test_ids = set(test_ids)

    image_paths = find_images()

    print(f"Images found: {len(image_paths)}")
    print(f"Train images: {len(train_ids)}")
    print(f"Validation images: {len(val_ids)}")
    print(f"Test images: {len(test_ids)}")
    print("Preparing pest object crops...")

    counts = Counter()
    skipped_xml = 0
    missing_images = 0
    bad_boxes = 0

    split_sets = {
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
    }

    for split, ids in split_sets.items():
        for image_id in ids:
            image_path = image_paths.get(image_id)
            xml_path = ANNOTATION_DIR / f"{image_id}.xml"

            if image_path is None:
                missing_images += 1
                continue

            if not xml_path.exists():
                skipped_xml += 1
                continue

            roots = read_annotations(xml_path)
            if not roots:
                skipped_xml += 1
                continue

            try:
                with Image.open(image_path) as source:
                    image = source.convert("RGB")
            except Exception:
                missing_images += 1
                continue

            width, height = image.size

            for root in roots:
                for obj in root.findall("object"):
                    name_element = obj.find("name")
                    box = obj.find("bndbox")

                    if name_element is None or box is None:
                        continue

                    label = (name_element.text or "").strip()
                    if not label:
                        continue

                    try:
                        xmin = int(float(box.findtext("xmin", "0")))
                        ymin = int(float(box.findtext("ymin", "0")))
                        xmax = int(float(box.findtext("xmax", "0")))
                        ymax = int(float(box.findtext("ymax", "0")))
                    except (ValueError, TypeError):
                        bad_boxes += 1
                        continue

                    # Clamp coordinates to image boundaries.
                    xmin = max(0, min(xmin, width))
                    xmax = max(0, min(xmax, width))
                    ymin = max(0, min(ymin, height))
                    ymax = max(0, min(ymax, height))

                    if xmax <= xmin or ymax <= ymin:
                        bad_boxes += 1
                        continue

                    class_dir = OUTPUT_DIR / split / f"class_{label}"
                    class_dir.mkdir(parents=True, exist_ok=True)

                    crop_path = class_dir / (
                        f"{image_id}_{counts[split + '_' + label]:05d}.jpg"
                    )

                    try:
                        crop = image.crop((xmin, ymin, xmax, ymax))
                        if crop.width < 2 or crop.height < 2:
                            bad_boxes += 1
                            continue

                        crop.save(crop_path, "JPEG", quality=92)
                        counts[split + "_" + label] += 1
                        counts[split] += 1
                    except Exception:
                        bad_boxes += 1

    print("\n===== PREPROCESSING COMPLETE =====")
    print(f"Train crops: {counts['train']}")
    print(f"Validation crops: {counts['val']}")
    print(f"Test crops: {counts['test']}")
    print(f"Skipped XML files: {skipped_xml}")
    print(f"Missing/unreadable images: {missing_images}")
    print(f"Invalid boxes: {bad_boxes}")
    print(f"Output folder: {OUTPUT_DIR}")

    for split in ("train", "val", "test"):
        folder = OUTPUT_DIR / split
        classes = (
            len([p for p in folder.iterdir() if p.is_dir()])
            if folder.exists()
            else 0
        )
        print(f"{split} classes: {classes}")


if __name__ == "__main__":
    main()