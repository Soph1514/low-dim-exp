import torch
from torch import nn
from torch.utils.data import DataLoader

from low_dim_exp.abmill.model import ABMIL
from low_dim_exp.abmill.train import train_one_epoch
from low_dim_exp.datasets.base import collate_single
from low_dim_exp.datasets.icaird import IcairdDataset, read_index
from low_dim_exp.paths import embeddings_root, index_csv

root = embeddings_root()
records = read_index(index_csv(), "train", root=root)
ds = IcairdDataset(root, records, "uni", "binary")
loader = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=collate_single)

model = ABMIL(in_dim=1024)
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(100):
    loss = train_one_epoch(model, loader, loss_fn, optimizer)
    print(epoch, loss, flush=True)