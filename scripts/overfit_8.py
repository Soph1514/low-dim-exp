import torch
from torch import nn
from torch.utils.data import DataLoader

from low_dim_exp.abmil.model import ABMIL
from low_dim_exp.abmil.train import fit
from low_dim_exp.datasets.base import collate_single
from low_dim_exp.datasets.icaird import IcairdDataset, read_index
from low_dim_exp.paths import embeddings_root, index_csv
from low_dim_exp.seeds import set_seed


set_seed(1)
root = embeddings_root()
records = read_index(index_csv(), "train", root=root)
ds = IcairdDataset(root, records, "uni", "binary")
loader = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=collate_single)

model = ABMIL(in_dim=1024)
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

 # same slides as training for now
eval_loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_single)

history = fit(model, loader, eval_loader, loss_fn, optimizer, epochs=20)

best = max(history, key=lambda h: h["valid_auc"])
print("best epoch:", best)