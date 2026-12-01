
"""Which slides one configuration gets wrong across its seeds, by subcategory.

Point it at a configuration folder holding seed0/, seed1/, ... (e.g. results/binary/uni/none).
Writes one row per misclassified slide to errors_<split>.csv in that folder.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import click

from low_dim_exp.cli.paths import index_csv
from low_dim_exp.datasets.icaird import read_index


def wrong_slides(path: Path) -> list[str]:
    """Ids of the slides whose highest-probability class is not the true one."""
    wrong = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            probs = {k.removeprefix("prob_"): float(v) for k, v in row.items() if k.startswith("prob_")}
            if max(probs, key=probs.get) != row["label"]:
                wrong.append(row["slide_id"])
    return wrong


@click.command()
@click.argument("config_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--split", type=click.Choice(["valid", "test"]), default="valid", show_default=True)
def main(config_dir, split):
    files = sorted(config_dir.glob(f"seed*/predictions_{split}.csv"))
    if not files:
        raise click.UsageError(f"no seed*/predictions_{split}.csv under {config_dir}")
    records = {r.slide_id: r for r in read_index(index_csv(), split)}

    n_wrong = Counter()                         # slide id -> how many seeds got it wrong
    for path in files:
        wrong = wrong_slides(path)
        n_wrong.update(wrong)
        click.echo(f"{path.parent.name}: {len(wrong)} wrong")

    # error rate per subcategory, averaged over seeds
    sizes = Counter(r.subcategory for r in records.values())
    errors = Counter()
    for s, n in n_wrong.items():
        errors[records[s].subcategory] += n
    click.echo("\nerror rate by subcategory:")
    for sub in sorted(sizes, key=lambda s: -errors[s] / sizes[s]):
        click.echo(f"  {sub:22} {errors[sub] / (sizes[sub] * len(files)):6.1%}")

    always = sorted(s for s, n in n_wrong.items() if n == len(files))
    click.echo(f"\nwrong in every seed ({len(always)}):")
    for s in always:
        click.echo(f"  {s}  {records[s].subcategory}")

    out = config_dir / f"errors_{split}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slide_id", "category", "subcategory", "seeds_wrong"])
        for s, n in n_wrong.most_common():
            writer.writerow([s, records[s].category, records[s].subcategory, n])
    click.echo(f"\nwrote {out}")


if __name__ == "__main__":
    main()
