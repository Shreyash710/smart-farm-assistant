import zipfile
from pathlib import Path
from collections import Counter

p = (
    Path.home()
    / "Downloads"
    / "6  indian Fruit crops Fruit and Leaf Disease Dataset.zip"
)

with zipfile.ZipFile(p) as z:

    imgs = [
        x for x in z.namelist()
        if Path(x).suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }
    ]

    for crop in ["Mango", "Citrus"]:

        print()
        print("=" * 70)
        print(crop.upper())
        print("=" * 70)

        hits = [
            x for x in imgs
            if crop.lower() in x.lower()
        ]

        c = Counter()

        for x in hits:
            parts = Path(x).parts

            if len(parts) >= 2:
                c[parts[1]] += 1
            else:
                c["ROOT"] += 1

        for k, v in c.most_common():
            print(f"{k:35s} {v:5d}")
