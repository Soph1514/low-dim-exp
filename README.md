# low-dim-exp

How far can foundation-model patch embeddings be compressed before attention-based
multiple instance learning (ABMIL) breaks?

The experiments compress UNI patch
embeddings (1,024-d) with PCA and measure what that does to ABMIL slide classification on the
iCAIRD cervical biopsy dataset.

## Data

This project uses the Cervical Whole Slide Images Dataset (Um et al., 2024),
BioImage Archive, https://doi.org/10.6019/S-BIAD1168, licensed under CC BY 4.0. Slide IDs and labels in the
results folders come from this dataset. Slides were converted to UNI patch
embeddings for the experiments.
