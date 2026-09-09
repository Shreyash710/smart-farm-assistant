from pathlib import Path
import io
import random
import zipfile

OUT = Path("data/peach_nutrient")

for split in ["train", "val", "test"]:
    for cls in ["Healthy", "Nutrient Deficiency"]:
        (OUT / split / cls).mkdir(
            parents=True,
            exist_ok=True,
        )

outer_path = (
    Path.home()
    / "Downloads"
    / "Dataset Efficientnet-based robust recognition of peach plant diseases in field images.zip"
)

nested_name = (
    "Dataset Efficientnet-based robust recognition of peach plant diseases in field images/"
    "Peach_Dataset.zip"
)

with zipfile.ZipFile(outer_path) as outer:
    nested_bytes = outer.read(nested_name)

with zipfile.ZipFile(io.BytesIO(nested_bytes)) as z:

    members = [
        name
        for name in z.namelist()
        if name.lower().endswith(".jpg")
    ]

    healthy = [
        x
        for x in members
        if "/healthy/" in x.lower()
    ]

    nutrient = [
        x
        for x in members
        if "/nutreint deficency/" in x.lower()
    ]

    print("Healthy:", len(healthy))
    print("Nutrient:", len(nutrient))

    rng = random.Random(42)

    rng.shuffle(healthy)
    rng.shuffle(nutrient)

    def split_items(items):
        n = len(items)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)

        return {
            "train": items[:n_train],
            "val": items[n_train:n_train + n_val],
            "test": items[n_train + n_val:],
        }

    split_map = {
        "Healthy": split_items(healthy),
        "Nutrient Deficiency": split_items(nutrient),
    }

    for cls, splits in split_map.items():

        for split, items in splits.items():

            target = OUT / split / cls

            for idx, member in enumerate(items):

                output = (
                    target
                    / f"{idx:04d}{Path(member).suffix.lower()}"
                )

                with z.open(member) as src:
                    output.write_bytes(src.read())

print()
print("Extraction complete.")

for split in ["train", "val", "test"]:

    for cls in ["Healthy", "Nutrient Deficiency"]:

        count = len(
            list(
                (OUT / split / cls).glob("*")
            )
        )

        print(
            f"{split:5s} | "
            f"{cls:20s} | "
            f"{count}"
        )
