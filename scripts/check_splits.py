from collections import Counter

from low_dim_exp.cli.config import RunConfig
from low_dim_exp.datasets.icaird import make_loader

cfg = RunConfig()

for split in ["train", "valid", "test"]:
    loader = make_loader(cfg, split, True)
    records = loader.dataset.records
    mix = Counter(r.category == "malignant" for r in records)
    print(
        f"{split:6} {len(loader):3} slides   "
        f"malignant={mix[True]}  not malignant={mix[False]}"
    )