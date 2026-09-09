from pathlib import Path
import io
import re
import tarfile
import zipfile
import random
import xml.etree.ElementTree as ET

ARCHIVE = (
    Path.home()
    / "Downloads"
    / "IP102_v1.1-20260828T143012Z-1-001.zip"
)

OUT = Path("data/pests/ip102_yolo_v2")

SELECTED = {
    1: "rice leaf roller",
    3: "paddy stem maggot",
    4: "asiatic rice borer",
    5: "yellow rice borer",
    6: "rice gall midge",
    7: "Rice Stemfly",
    8: "brown plant hopper",
    9: "white backed plant hopper",
    10: "small brown plant hopper",
    11: "rice water weevil",
    22: "red spider",
    23: "corn borer",
    24: "army worm",
    25: "aphids",
    33: "longlegged spider mite",
    62: "Brevipoalpus lewisi McGregor",
    27: "peach borer",
    67: "Ampelophaga",
    70: "Cicadella viridis",
    86: "Bactrocera tsuneonis",
    99: "Mango flat beak leafhopper",
    101: "Sternochetus frigidus",
    84: "Tetradacus c Bactrocera minax",
}

CLASS_IDS = sorted(SELECTED)
CLASS_TO_YOLO = {
    class_id: index
    for index, class_id in enumerate(CLASS_IDS)
}

print("Selected classes:")
for class_id in CLASS_IDS:
    print(
        f"{CLASS_TO_YOLO[class_id]:2d} "
        f"(IP102 {class_id:3d}) "
        f"{SELECTED[class_id]}"
    )

for split in ["train", "val", "test"]:
    (OUT / "images" / split).mkdir(
        parents=True,
        exist_ok=True,
    )
    (OUT / "labels" / split).mkdir(
        parents=True,
        exist_ok=True,
    )

with zipfile.ZipFile(ARCHIVE) as outer:

    trainval_ids = {
        x.strip()
        for x in outer.read(
            "IP102_v1.1/Detection/VOC2007/ImageSets/Main/trainval.txt"
        )
        .decode("utf-8", "ignore")
        .splitlines()
        if x.strip()
    }

    test_ids = {
        x.strip()
        for x in outer.read(
            "IP102_v1.1/Detection/VOC2007/ImageSets/Main/test.txt"
        )
        .decode("utf-8", "ignore")
        .splitlines()
        if x.strip()
    }

    image_tar = tarfile.open(
        fileobj=io.BytesIO(
            outer.read(
                "IP102_v1.1/Detection/VOC2007/JPEGImages.tar"
            )
        ),
        mode="r:*",
    )

    annotation_tar = tarfile.open(
        fileobj=io.BytesIO(
            outer.read(
                "IP102_v1.1/Detection/VOC2007/Annotations.tar"
            )
        ),
        mode="r:*",
    )

    annotations = {}

    for member in annotation_tar.getmembers():

        if not member.name.lower().endswith(".xml"):
            continue

        source = annotation_tar.extractfile(member)

        if source is None:
            continue

        try:
            root = ET.fromstring(
                source.read()
            )
        except ET.ParseError:
            print(
                f"Skipping malformed XML: "
                f"{member.name}"
            )
            continue

        filename_node = root.find("filename")

        if filename_node is None:
            continue

        image_id = (
            filename_node.text or ""
        ).strip()

        objects = []

        size = root.find("size")

        if size is None:
            continue

        width = int(
            size.findtext("width", "0")
        )
        height = int(
            size.findtext("height", "0")
        )

        if width <= 0 or height <= 0:
            continue

        for obj in root.findall("object"):

            name = (
                obj.findtext("name", "")
                .strip()
            )

            try:
                class_id = int(name)
            except ValueError:
                continue

            if class_id not in SELECTED:
                continue

            box = obj.find("bndbox")

            if box is None:
                continue

            xmin = float(
                box.findtext("xmin", "0")
            )
            ymin = float(
                box.findtext("ymin", "0")
            )
            xmax = float(
                box.findtext("xmax", "0")
            )
            ymax = float(
                box.findtext("ymax", "0")
            )

            xmin = max(0.0, min(xmin, width))
            xmax = max(0.0, min(xmax, width))
            ymin = max(0.0, min(ymin, height))
            ymax = max(0.0, min(ymax, height))

            if xmax <= xmin or ymax <= ymin:
                continue

            x_center = (
                (xmin + xmax) / 2.0
            ) / width

            y_center = (
                (ymin + ymax) / 2.0
            ) / height

            box_width = (
                xmax - xmin
            ) / width

            box_height = (
                ymax - ymin
            ) / height

            objects.append(
                (
                    CLASS_TO_YOLO[class_id],
                    x_center,
                    y_center,
                    box_width,
                    box_height,
                )
            )

        if objects:
            annotations[image_id] = (
                width,
                height,
                objects,
            )

    # 80/20 split of original trainval → train/val
    eligible_trainval = [
        image_id
        for image_id in trainval_ids
        if image_id in annotations
    ]

    eligible_test = [
        image_id
        for image_id in test_ids
        if image_id in annotations
    ]

    rng = random.Random(42)
    rng.shuffle(eligible_trainval)

    cut = int(
        len(eligible_trainval) * 0.80
    )

    train_ids = eligible_trainval[:cut]
    val_ids = eligible_trainval[cut:]

    split_ids = {
        "train": train_ids,
        "val": val_ids,
        "test": eligible_test,
    }

    image_members = {}

    for member in image_tar.getmembers():

        if not member.isfile():
            continue

        name = Path(member.name)

        if name.suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
        }:
            continue

        image_members[name.stem] = member

    counts = {
        split: 0
        for split in split_ids
    }

    for split, ids in split_ids.items():

        print()
        print("=" * 70)
        print(f"EXTRACTING {split.upper()}")
        print("=" * 70)

        for image_id in ids:

            member = image_members.get(
                image_id
            )

            if member is None:
                continue

            _, _, objects = annotations[
                image_id
            ]

            image_suffix = Path(
                member.name
            ).suffix.lower()

            image_out = (
                OUT
                / "images"
                / split
                / f"{image_id}{image_suffix}"
            )

            label_out = (
                OUT
                / "labels"
                / split
                / f"{image_id}.txt"
            )

            source = image_tar.extractfile(
                member
            )

            if source is None:
                continue

            image_out.write_bytes(
                source.read()
            )

            label_out.write_text(
                "\n".join(
                    " ".join(
                        f"{v:.6f}"
                        for v in obj
                    )
                    for obj in objects
                )
                + "\n",
                encoding="utf-8",
            )

            counts[split] += 1

    image_tar.close()
    annotation_tar.close()

print()
print("=" * 70)
print("IP102 V2 EXTRACTION COMPLETE")
print("=" * 70)

print(
    f"Train: {counts['train']}"
)
print(
    f"Val:   {counts['val']}"
)
print(
    f"Test:  {counts['test']}"
)

yaml_path = OUT / "data.yaml"

yaml_path.write_text(
    "path: .\n"
    "train: images/train\n"
    "val: images/val\n"
    "test: images/test\n\n"
    f"nc: {len(CLASS_IDS)}\n"
    "names:\n"
    + "\n".join(
        f"  {index}: '{SELECTED[class_id]}'"
        for class_id, index in CLASS_TO_YOLO.items()
    )
    + "\n",
    encoding="utf-8",
)

print()
print("YOLO config:")
print(yaml_path)
