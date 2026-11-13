from low_dim_exp.datasets.icaird import read_index, load_bag
from low_dim_exp.cli.paths import embeddings_root, index_csv

root = embeddings_root()
records = read_index(index_csv(), "train", root=root)

for r in records:
    labels = {}
    for t in ("binary", "4class", "9class"):
        bag = load_bag(root, r, "uni", t)
        labels[t] = bag.label
    print(r.slide_id, r.category, r.subcategory, labels)

bag = load_bag(root, records[0], "uni", "binary")
print(bag.features.shape, bag.features.dtype)