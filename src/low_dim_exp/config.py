from dataclasses import dataclass


@dataclass(frozen=True)
class RunConfig:
    dataset: str = "icaird"
    encoder: str = "uni2h"
    task: str = "binary"       
    seed: int = 0
    projection: str = "none"    
    dim: int | str | None = None 