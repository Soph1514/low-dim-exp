from click.testing import CliRunner

from low_dim_exp.__main__ import cli


def invoke(*args):
    return CliRunner().invoke(cli, list(args))


def test_train_passes_options_to_the_config(monkeypatch, tmp_path):
    configs = []
    monkeypatch.setattr(
        "low_dim_exp.cli.pipeline.train_run", lambda cfg: configs.append(cfg) or tmp_path
    )
    result = invoke("train", "--task", "4class", "--seed", "3", "--epochs", "5", "--lr", "0.001",
                    "--weight-decay", "0", "--dropout", "0.1", "--patience", "7")
    assert result.exit_code == 0, result.output
    cfg = configs[0]
    assert (cfg.task, cfg.seed, cfg.epochs, cfg.lr) == ("4class", 3, 5, 0.001)
    assert (cfg.weight_decay, cfg.dropout, cfg.patience) == (0.0, 0.1, 7)
    assert cfg.projection == "none" and cfg.dim is None


def test_run_calls_the_three_stages_in_order(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("low_dim_exp.cli.pipeline.train_run", lambda cfg: calls.append("train") or tmp_path)
    monkeypatch.setattr("low_dim_exp.cli.pipeline.evaluate_run", lambda run: calls.append("evaluate") or tmp_path)
    monkeypatch.setattr("low_dim_exp.cli.pipeline.report_run", lambda run: calls.append("report") or tmp_path)
    result = invoke("run")
    assert result.exit_code == 0, result.output
    assert calls == ["train", "evaluate", "report"]


def test_run_loops_over_the_seeds(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("low_dim_exp.cli.pipeline.train_run", lambda cfg: calls.append(("train", cfg.seed)) or tmp_path)
    monkeypatch.setattr("low_dim_exp.cli.pipeline.evaluate_run", lambda run: calls.append(("evaluate",)) or tmp_path)
    monkeypatch.setattr("low_dim_exp.cli.pipeline.report_run", lambda run: calls.append(("report",)) or tmp_path)
    result = invoke("run", "--seed", "2", "--seeds", "3")
    assert result.exit_code == 0, result.output
    assert calls == [("train", s) if stage == "train" else (stage,)
                     for s in (2, 3, 4) for stage in ("train", "evaluate", "report")]


def test_run_rejects_zero_seeds_and_bad_options_before_training(monkeypatch):
    trained = []
    monkeypatch.setattr("low_dim_exp.cli.pipeline.train_run", lambda cfg: trained.append(cfg))
    assert invoke("run", "--seeds", "0").exit_code == 2
    assert invoke("run", "--seeds", "3", "--projection", "pca").exit_code == 2    # pca needs --dim
    assert trained == []


def test_dim_is_parsed_as_number_or_id(monkeypatch, tmp_path):
    configs = []
    monkeypatch.setattr(
        "low_dim_exp.cli.pipeline.train_run", lambda cfg: configs.append(cfg) or tmp_path
    )
    invoke("train", "--projection", "pca", "--dim", "128")
    invoke("train", "--projection", "pca", "--dim", "id")
    assert [c.dim for c in configs] == [128, "id"]


def test_bad_option_combinations_are_usage_errors():
    assert invoke("train", "--projection", "pca").exit_code == 2           # pca needs --dim
    assert invoke("train", "--dim", "64").exit_code == 2                   # dim needs a projection
    assert invoke("train", "--projection", "pca", "--dim", "abc").exit_code == 2
    assert invoke("train", "--task", "binry").exit_code == 2


def test_evaluate_and_report_need_an_existing_run_dir(tmp_path):
    assert invoke("evaluate").exit_code == 2
    assert invoke("evaluate", "--run-dir", str(tmp_path / "missing")).exit_code == 2
    assert invoke("report", "--run-dir", str(tmp_path / "missing")).exit_code == 2
