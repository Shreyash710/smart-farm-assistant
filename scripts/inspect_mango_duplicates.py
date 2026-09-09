from pathlib import Path
import zipfile
import hashlib
from collections import defaultdict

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
        and any(
            k.lower() in x.lower()
            for k in [
                "mango bacterial canker",
                "healthy mango fruit",
                "disease mango fruit",
            ]
        )
    ]

    groups = defaultdict(list)

    for x in imgs:
        digest = hashlib.md5(
            z.read(x)
        ).hexdigest()

        groups[digest].append(x)

    duplicate_groups = [
        v for v in groups.values()
        if len(v) > 1
    ]

    print("Mango files:", len(imgs))
    print("Unique contents:", len(groups))
    print(
        "Duplicate groups:",
        len(duplicate_groups),
    )
    print(
        "Duplicate extra copies:",
        sum(
            len(v) - 1
            for v in duplicate_groups
        ),
    )

    print()
    print("Examples:")

    for group in duplicate_groups[:10]:
        print("---")
        for item in group:
            print(item)
