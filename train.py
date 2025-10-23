import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_dense_adj
from gat import GatLayerMultiHead

dataset = Planetoid(root="/tmp/Cora", name="Cora")
data = dataset[0]

adj = to_dense_adj(data.edge_index)[0]


class GATNet(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, heads=4):
        super().__init__()
        self.gat1 = GatLayerMultiHead(
            in_dim, hidden_dim, num_heads=heads, concat=True)
        self.gat2 = GatLayerMultiHead(
            hidden_dim * heads, out_dim, num_heads=1, concat=False
        )

    def forward(self, h, adj):
        h = self.gat1(h, adj)
        h = self.gat2(h, adj)
        return F.log_softmax(h, dim=1)


device = "cuda"
model = GATNet(
    dataset.num_features, hidden_dim=8, out_dim=dataset.num_classes, heads=8
).to(device)
adj = adj.to(device)
x = data.x.to(device)
y = data.y.to(device)
train_mask = data.train_mask.to(device)
test_mask = data.test_mask.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
criterion = nn.NLLLoss()

for epoch in range(500):
    model.train()
    optimizer.zero_grad()
    out = model(x, adj)
    loss = criterion(out[train_mask], y[train_mask])
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        pred = out.argmax(dim=1)
        correct = (pred[test_mask] == y[test_mask]).sum()
        acc = int(correct) / int(test_mask.sum())

    if epoch % 10 == 0:
        print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | Test Acc: {acc:.4f}")
