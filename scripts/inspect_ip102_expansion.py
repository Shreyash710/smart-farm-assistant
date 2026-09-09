from pathlib import Path
import zipfile
import tarfile
import io
import re
from collections import Counter

p = (
    Path.home()
    / "Downloads"
    / "IP102_v1.1-20260828T143012Z-1-001.zip"
)

wanted = {
    27: "peach borer",
    55: "Thrips",
    60: "Viteus vitifoliae",
    61: "Colomerus vitis",
    62: "Brevipoalpus lewisi McGregor",
    63: "oides decempunctata",
    64: "Polyphagotars onemus latus",
    67: "Ampelophaga",
    70: "Cicadella viridis",
    72: "Trialeurodes vaporariorum",
    73: "Erythroneura apicalis",
    75: "Panonchus citri McGregor",
    77: "Icerya purchasi Maskell",
    78: "Unaspis yanonensis",
    79: "Ceroplastes rubens",
    80: "Chrysomphalus aonidum",
    81: "Parlatoria zizyphus Lucus",
    82: "Nipaecoccus vastalor",
    83: "Aleurocanthus spiniferus",
    84: "Tetradacus c Bactrocera minax",
    85: "Dacus dorsalis(Hendel)",
    86: "Bactrocera tsuneonis",
    89: "Phyllocnistis citrella Stainton",
    90: "Toxoptera citricidus",
    91: "Toxoptera aurantii",
    92: "Aphis citricola Vander Goot",
    93: "Scirtothrips dorsalis Hood",
    99: "Mango flat beak leafhopper",
    100: "Rhytidodera bowrinii white",
    101: "Sternochetus frigidus",
}

counts = Counter()

with zipfile.ZipFile(p) as outer:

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

            ids = re.findall(
                r"<name>\s*(\d+)\s*</name>",
                text,
            )

            for class_id in ids:

                class_num = int(class_id)

                if class_num in wanted:
                    counts[class_num] += 1

print()
print("SELECTED IP102 CLASSES")
print("=" * 70)

for class_id, name in wanted.items():

    print(
        f"{class_id:3d} "
        f"{name:40s} "
        f"{counts[class_id]:6d}"
    )
