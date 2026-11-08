from low_dim_exp.config import RunConfig
from low_dim_exp.pipeline import train_run

out = train_run(RunConfig(epochs=2))
print("wrote", out)