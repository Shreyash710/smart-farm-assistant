from pathlib import Path
import zipfile
import tarfile
import io
import re
from collections import Counter, defaultdict

p = (
    Path.home()
    / "Downloads"
    / "IP102_v1.1-20260828T143012Z-1-001.zip"
)

wanted = {
    27: "peach borer",
    60: "Viteus vitifoliae",
    61: "Colomerus vitis",
    62: "Brevipoalpus lewisi McGregor",
    63: "oides decempunctata",
    64: "Polyphagotars onemus latus",
    67: "Ampelophaga",
    70: "Cicadella viridis",
    72: "Trialeurodes vaporariorum",
    73: "Erythroneura apicalis",
    77: "Icerya purchasi Maskell",
    78: "Unaspis yanonensis",
    79: "Ceroplastes rubens",
    82: "Nipaecoccus vastalor",
    83: "Aleurocanthus spiniferus",
    84: "Tetradacus c Bactrocera minax",
    86: "Bactrocera tsuneonis",
    92: "Aphis citricola Vander Goot",
    99: "Mango flat beak leafhopper",
    100: "Rhytidodera bowrinii white",
    101: "Sternochetus frigidus",
}

image_ids = {}
split_members = {}

with zipfile.ZipFile(p) as outer:

    # Read official split lists
    trainval = outer.read(
        "IP102_v1.1/Detection/VOC2007/ImageSets/Main/trainval.txt"
    ).decode("utf-8", "ignore").splitlines()

    test = outer.read(
        "IP102_v1.1/Detection/VOC2007/ImageSets/Main/test.txt"
    ).decode("utf-8", "ignore").splitlines()

    split_ids = {
        "trainval": set(x.strip() for x in trainval if x.strip()),
        "test": set(x.strip() for x in test if x.strip()),
    }

    data = outer.read(
        "IP102_v1.1/Detection/VOC2007/Annotations.tar"
    )

    with tarfile.open(
        fileobj=io.BytesIO(data)
    ) as tar:

        for member in tar.getmembers():

            if not member.name.lower().endswith(".xml"):
                continue

            f = tar.extractfile(member)

            if f is None:
                continue

            text = f.read().decode(
                "utf-8",
                "ignore",
            )

            image_id_match = re.search(
                r"<filename>\s*([^<]+)\s*</filename>",
                text,
            )

            if not image_id_match:
                continue

            image_id = image_id_match.group(1).strip()

            ids = re.findall(
                r"<name>\s*(\d+)\s*</name>",
                text,
            )

            classes_in_image = {
                int(x)
                for x in ids
                if int(x) in wanted
            }

            if not classes_in_image:
                continue

            split = (
                "test"
                if image_id in split_ids["test"]
                else "trainval"
            )

            for class_id in classes_in_image:
                key = (class_id, split)
                image_ids[key] = image_ids.get(key, 0) + 1

print()
print("PROMISING IP102 CLASSES - IMAGE COUNTS")
print("=" * 75)

for class_id, name in wanted.items():

    trainval_count = image_ids.get(
        (class_id, "trainval"),
        0,
    )

    test_count = image_ids.get(
        (class_id, "test"),
        0,
    )

    print(
        f"{class_id:3d} "
        f"{name:42s} "
        f"trainval={trainval_count:5d} "
        f"test={test_count:5d}"
    )
