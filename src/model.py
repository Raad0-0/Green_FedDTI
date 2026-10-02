import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_add_pool, global_mean_pool


class DrugGINEncoder(nn.Module):
  """Graph Isomorphism Network (GIN) encoder for molecular drug graphs."""

  def __init__(
      self, num_node_features=9, hidden_dim=128, num_layers=3, dropout=0.1
  ):
    super().__init__()
    self.num_layers = num_layers
    self.dropout = dropout

    self.convs = nn.ModuleList()
    self.bns = nn.ModuleList()

    # Input layer
    mlp_in = nn.Sequential(
        nn.Linear(num_node_features, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
    )
    self.convs.append(GINConv(mlp_in, train_eps=True))
    self.bns.append(nn.BatchNorm1d(hidden_dim))

    # Intermediate layers
    for _ in range(num_layers - 1):
      mlp = nn.Sequential(
          nn.Linear(hidden_dim, hidden_dim),
          nn.BatchNorm1d(hidden_dim),
          nn.ReLU(),
          nn.Linear(hidden_dim, hidden_dim),
      )
      self.convs.append(GINConv(mlp, train_eps=True))
      self.bns.append(nn.BatchNorm1d(hidden_dim))

    # Final projection
    self.proj = nn.Linear(hidden_dim * 2, hidden_dim)

  def forward(self, x, edge_index, batch):
    h = x
    for i in range(self.num_layers):
      h = self.convs[i](h, edge_index)
      h = self.bns[i](h)
      h = F.relu(h)
      h = F.dropout(h, p=self.dropout, training=self.training)

    # Multi-scale pooling: mean + sum pooling concatenated
    h_mean = global_mean_pool(h, batch)
    h_add = global_add_pool(h, batch)
    h_pool = torch.cat([h_mean, h_add], dim=-1)

    return F.relu(self.proj(h_pool))


class CellLineEncoder(nn.Module):
  """Dense MLP encoder for cell line microRNA expression profiles."""

  def __init__(self, input_dim=734, hidden_dim=128, dropout=0.2):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(input_dim, 256),
        nn.LayerNorm(256),
        nn.ReLU(),
        nn.Dropout(p=dropout),
        nn.Linear(256, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
    )

  def forward(self, mirna_vector):
    return self.net(mirna_vector)


class GreenFedDTIModel(nn.Module):
  """Dual-branch GIN + miRNA Deep Learning Model for IC50 Prediction."""

  def __init__(
      self,
      node_features=9,
      mirna_dim=734,
      hidden_dim=128,
      gin_layers=3,
      dropout=0.2,
  ):
    super().__init__()
    self.drug_encoder = DrugGINEncoder(
        num_node_features=node_features,
        hidden_dim=hidden_dim,
        num_layers=gin_layers,
        dropout=dropout,
    )
    self.cell_encoder = CellLineEncoder(
        input_dim=mirna_dim, hidden_dim=hidden_dim, dropout=dropout
    )

    # Fusion regression head: [h_drug; h_cell] -> scalar
    self.regressor = nn.Sequential(
        nn.Linear(hidden_dim * 2, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(),
        nn.Dropout(p=dropout),
        nn.Linear(hidden_dim, 64),
        nn.ReLU(),
        nn.Linear(64, 1),
    )

  def forward(self, drug_graph, cell_mirna):
    h_drug = self.drug_encoder(
        drug_graph.x, drug_graph.edge_index, drug_graph.batch
    )
    h_cell = self.cell_encoder(cell_mirna)

    h_fused = torch.cat([h_drug, h_cell], dim=-1)
    out = self.regressor(h_fused)
    return out