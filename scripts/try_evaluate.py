import csv
import json
from pathlib import Path

from low_dim_exp.cli.pipeline import evaluate_run

run = Path("results/binary/uni/none/seed0")
metrics = json.loads(evaluate_run(run).read_text())

history = list(csv.DictReader(open(run / "history.csv")))
print("best valid auc in history:", max(float(r["valid_auc"]) for r in history))
print("valid auc from evaluate  :", metrics["valid"]["auc"])
print("test:", metrics["test"])