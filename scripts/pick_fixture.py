"""Pick a small fixture of slides per split and write their zarr folder names."""
import csv
import random

import click


@click.command()
@click.option("--index", "index_csv", default="dev-data/index.csv")
@click.option("--malignant", default=4, help="malignant slides per split")
@click.option("--other", default=8, help="non-malignant slides per split")
@click.option("--seed", default=0)
@click.option("--out", default="dev-data/fixture_slides.txt")
def main(index_csv, malignant, other, seed, out):
    rng = random.Random(seed)

    # group slide ids by (split, is_malignant)
    groups = {}
    with open(index_csv, newline="") as f:
        for row in csv.DictReader(f):
            slide_id = row["slide"].removesuffix(".ome.tiff")
            key = (row["split"], row["category"] == "malignant")
            groups.setdefault(key, []).append(slide_id)

    chosen = []
    for (split, is_malignant), ids in sorted(groups.items()):
        n = malignant if is_malignant else other
        ids = sorted(ids)      # sort first so the shuffle is reproducible
        rng.shuffle(ids)
        picked = ids[:n]
        print(f"{split:6} malignant={is_malignant!s:5} picked {len(picked)} of {len(ids)}")
        chosen += picked

    with open(out, "w") as f:
        for slide_id in chosen:
            f.write(f"{slide_id}.embeddings.zarr\n")
    print(f"wrote {len(chosen)} names to {out}")


if __name__ == "__main__":
    main()