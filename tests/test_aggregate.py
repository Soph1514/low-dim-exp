import csv
import json

from low_dim_exp.cli.aggregate import aggregate_results, summary_markdown
from low_dim_exp.cli.config import RunConfig, save_config


def make_run(root, seed, projection="none", dim=None, evaluated=True, auc=0.8, splits=("valid",)):
    run = root / f"{projection}{dim or ''}" / f"seed{seed}"
    save_config(RunConfig(seed=seed, projection=projection, dim=dim), run / "config.json")
    if evaluated:
        scores = {
            "n_slides": 12, "auc": auc, "balanced_accuracy": 0.7,
            "per_class_recall": [1.0, 0.5], "confusion_matrix": [[8, 0], [2, 2]],
        }
        (run / "metrics.json").write_text(json.dumps({s: scores for s in splits}))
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
    assert rows[0]["valid_auc"] == "0.8" and rows[0]["best_epoch"] == "1"
    assert "test_auc" not in rows[0]                             # test was never scored


def test_only_single_numbers_become_columns(tmp_path):
    make_run(tmp_path, seed=0, splits=("valid", "test"))
    columns = read_rows(aggregate_results(tmp_path))[0].keys()
    assert "valid_balanced_accuracy" in columns and "test_n_slides" in columns
    assert not any("confusion_matrix" in c or "per_class_recall" in c for c in columns)


def test_timing_becomes_columns_when_a_run_has_timing(tmp_path):
    timed = make_run(tmp_path, seed=0)
    make_run(tmp_path, seed=1)                                   # no timing.json: still fine
    (timed / "timing.json").write_text(json.dumps({
        "train": {"fit_seconds": 12.5, "median_epoch_seconds": 0.2, "compute_seconds": 5.0,
                  "data_seconds": 4.0, "epochs": 50},
        "inference_valid": {"n_slides": 12, "seconds_per_slide": 0.01},
    }))
    rows = read_rows(aggregate_results(tmp_path))
    assert rows[0]["fit_seconds"] == "12.5" and rows[0]["valid_seconds_per_slide"] == "0.01"
    assert rows[1]["fit_seconds"] == ""
    assert "epochs" not in rows[0]                               # only the headline numbers


def test_summary_shows_timings_when_the_runs_have_them(tmp_path):
    for seed, (fit, per_slide) in enumerate([(10.0, 0.010), (20.0, 0.030)]):
        run = make_run(tmp_path, seed=seed)
        (run / "timing.json").write_text(json.dumps({
            "train": {"fit_seconds": fit, "median_epoch_seconds": fit / 10},
            "inference_valid": {"n_slides": 12, "seconds_per_slide": per_slide},
        }))
    text = summary_markdown(aggregate_results(tmp_path))
    assert "Train time (s)" in text and "Median epoch (s)" in text
    assert "15.00 ± 7.07" in text                                # fit seconds over the 2 seeds
    assert "Inference (ms/slide)" in text and "20.00 ± 14.14" in text   # 10 ms and 30 ms


def test_summary_has_no_timing_columns_without_timing(tmp_path):
    make_run(tmp_path, seed=0)
    text = summary_markdown(aggregate_results(tmp_path))
    assert "Train time" not in text and "Inference" not in text


def test_runs_without_metrics_are_skipped(tmp_path):
    make_run(tmp_path, seed=0)
    make_run(tmp_path, seed=1, evaluated=False)
    assert len(read_rows(aggregate_results(tmp_path))) == 1


def test_summary_is_mean_and_sd_over_seeds(tmp_path):
    for seed, auc in enumerate([0.6, 0.8, 1.0]):
        make_run(tmp_path, seed=seed, auc=auc)
    make_run(tmp_path, seed=0, projection="pca", dim=64, auc=0.9)
    text = summary_markdown(aggregate_results(tmp_path))
    assert "## binary / uni (valid)" in text
    assert "(test)" not in text                                  # test was never scored
    assert "| uncompressed | 3 | 0.80 ± 0.20 |" in text        # mean and sd of 0.6, 0.8, 1.0
    assert "| pca 64 | 1 | 0.90 |" in text                       # one seed: no ±
    assert "Sensitivity" not in text                             # not in these runs, so no column


def test_summary_has_a_section_per_scored_split(tmp_path):
    for seed in range(2):
        make_run(tmp_path, seed=seed, splits=("valid", "test"))
    text = summary_markdown(aggregate_results(tmp_path))
    assert "## binary / uni (valid)" in text and "## binary / uni (test)" in text
    assert text.index("(valid)") < text.index("(test)")          # valid first


def test_seed_count_only_counts_runs_scored_on_that_split(tmp_path):
    make_run(tmp_path, seed=0, splits=("valid", "test"))
    make_run(tmp_path, seed=1)                                   # valid only
    text = summary_markdown(aggregate_results(tmp_path))
    valid_part, test_part = text.split("(test)")
    assert "| uncompressed | 2 |" in valid_part
    assert "| uncompressed | 1 |" in test_part
