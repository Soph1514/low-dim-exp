# low-dim-exp

How far can foundation-model patch embeddings be compressed before attention-based
multiple instance learning (ABMIL) breaks?

The experiments compress UNI2-h patch
embeddings (1,536-d) with PCA and measure what that does to ABMIL slide classification on the
iCAIRD cervical biopsy dataset.

## Project structure

```
low-dim-exp/
├── pyproject.toml
├── .env                      # local paths, not committed
├── scripts/                  # helper scripts (sweeps, Slurm)
├── tests/
└── src/low_dim_exp/
    ├── config.py             # RunConfig (dataset, task, seed, projection, dim)
    ├── paths.py              # locations for inputs and results 
    ├── seeds.py              
    ├── intrinsic_dim.py      # intrinsic dimension of the training patches
    ├── metrics/              # AUC, F1 
    ├── datasets/
    │   ├── base.py           # Bag: one slide (patch features + label)
    │   └── icaird.py         # reads iCAIRD bags from disk, one bag at a time
    ├── projectors/
    │   └── pca.py            # PCA fit on training patches 
    ├── abmill/
    │   ├── model.py          # ABMIL
    │   ├── train.py          
    │   └── evaluate.py       # test-set predictions, attention weights, AUC
    └── cli/
        ├── main.py           # registers the commands
        ├── run.py            
        ├── fit_pca.py       
        ├── estimate_id.py   
        ├── logging.py        
        └── timing.py         # tracking compute time and GPU
```