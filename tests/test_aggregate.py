import csv
import json

from low_dim_exp.cli.aggregate import aggregate_results, summary_markdown
from low_dim_exp.cli.config import RunConfig, save_config


def make_run(root, seed, projection="none", dim=None, evaluated=True, auc=0.8):
    run = root / f"{projection}{dim or ''}" / f"seed{seed}"
    save_config(RunConfig(seed=seed, projection=projection, dim=dim), run / "config.json")
    if evaluated:
        scores = {
            "n_slides": 12, "auc": auc, "balanced_accuracy": 0.7,
            "per_class_recall": [1.0, 0.5], "confusion_matrix": [[8, 0], [2, 2]],
        }
        (run / "metrics.json").write_text(json.dumps({"valid": scores, "test": scores}))
        (run / "history.csv").write_text(
            "epoch,train_loss,valid_loss,valid_auc,is_best\n0,1.0,1.0,0.5,0\n1,0.5,0.5,0.6,1\n"
        )
    return run


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_one_row_per_run_uncompressed_first(tmp_path):
    make_run(tmp_path, seed=1, projection="pca", dim=64)
    make_run(tmp_path, seed=0, projection="pca", dim=64)
    make_run(tmp_path, seed=0)
    rows = read_rows(aggregate_results(tmp_path))
    assert [(r["projection"], r["dim"], r["seed"]) for r in rows] == [
        ("none", "", "0"), ("pca", "64", "0"), ("pca", "64", "1"),
    ]
    assert rows[0]["test_auc"] == "0.8" and rows[0]["best_epoch"] == "1"


def test_only_single_numbers_become_columns(tmp_path):
    make_run(tmp_path, seed=0)
    columns = read_rows(aggregate_results(tmp_path))[0].keys()
    assert "valid_balanced_accuracy" in columns and "test_n_slides" in columns
    assert not any("confusion_matrix" in c or "per_class_recall" in c for c in columns)


def test_runs_without_metrics_are_skipped(tmp_path):
    make_run(tmp_path, seed=0)
    make_run(tmp_path, seed=1, evaluated=False)
    assert len(read_rows(aggregate_results(tmp_path))) == 1


def test_summary_is_mean_and_sd_over_seeds(tmp_path):
    for seed, auc in enumerate([0.6, 0.8, 1.0]):
        make_run(tmp_path, seed=seed, auc=auc)
    make_run(tmp_path, seed=0, projection="pca", dim=64, auc=0.9)
    text = summary_markdown(aggregate_results(tmp_path))
    assert "## binary / uni" in text
    assert "valid" not in text.lower()                           # test results only
    assert "| uncompressed | 3 | 0.80 ± 0.20 |" in text        # mean and sd of 0.6, 0.8, 1.0
    assert "| pca 64 | 1 | 0.90 |" in text                       # one seed: no ±
    assert "Sensitivity" not in text                             # not in these runs, so no column
