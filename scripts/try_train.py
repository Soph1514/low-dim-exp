from low_dim_exp.cli.config import RunConfig
from low_dim_exp.cli.pipeline import train_run

out = train_run(RunConfig(epochs=2))
print("wrote", out)