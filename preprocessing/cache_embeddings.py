import json
from pathlib import Path
import sys
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import GreenFedDTIModel

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Caching embeddings on device: {device}")

    # 1. Load Pretrained Backbone
    model = GreenFedDTIModel(
        node_features=9,
        mirna_dim=734,
        hidden_dim=128,
        gin_layers=3,
        dropout=0.2,
    ).to(device)

    ckpt_path = CHECKPOINT_DIR / "stageA_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing Stage A checkpoint at {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # 2. Cache Drug Graph Embeddings
    drug_graphs_path = PROCESSED_DIR / "drug_graphs.pt"
    drug_graphs = torch.load(
        drug_graphs_path, map_location=device, weights_only=False
    )
    print(f"Loaded {len(drug_graphs)} molecular graphs.")

    drug_embeddings = {}
    with torch.no_grad():
        for drug_id, graph in drug_graphs.items():
            graph = graph.to(device)
            batch_idx = (
                graph.batch
                if hasattr(graph, "batch") and graph.batch is not None
                else torch.zeros(
                    graph.x.size(0), dtype=torch.long, device=device
                )
            )
            # Forward pass through GIN encoder with explicit components
            z_drug = model.drug_encoder(
                graph.x, graph.edge_index, batch=batch_idx
            )
            drug_embeddings[str(drug_id)] = z_drug.cpu().squeeze(0)

    # 3. Cache Cell Line miRNA Embeddings
    mirna_path = PROCESSED_DIR / "mirna_features.pt"
    mirna_dict = torch.load(mirna_path, map_location=device, weights_only=False)
    print(f"Loaded {len(mirna_dict)} cell line miRNA profiles.")

    cell_embeddings = {}
    with torch.no_grad():
        for cosmic_id, mirna_tensor in mirna_dict.items():
            mirna_tensor = mirna_tensor.to(device).unsqueeze(0)
            # Forward pass through miRNA MLP encoder only
            z_cell = model.cell_encoder(mirna_tensor)
            cell_embeddings[str(cosmic_id)] = z_cell.cpu().squeeze(0)

    # 4. Verify Numerical Parity on a Sample Triplet
    test_drug_id = list(drug_graphs.keys())[0]
    test_cell_id = list(mirna_dict.keys())[0]

    cached_drug_z = drug_embeddings[str(test_drug_id)].to(device).unsqueeze(0)
    cached_cell_z = cell_embeddings[str(test_cell_id)].to(device).unsqueeze(0)

    cached_fusion = torch.cat([cached_drug_z, cached_cell_z], dim=1)
    cached_pred = model.regressor(cached_fusion)

    full_graph = drug_graphs[test_drug_id].to(device)
    full_mirna = mirna_dict[test_cell_id].to(device).unsqueeze(0)
    full_pred = model(full_graph, full_mirna)

    diff = torch.abs(cached_pred - full_pred).item()
    print(
        f"Verification parity check (Absolute difference): {diff:.8e}"
    )  # Must be < 1e-6
    assert diff < 1e-5, (
        f"Mismatch between cached and end-to-end forward pass: {diff}"
    )

    # 5. Save Cached Embeddings
    out_drug_path = PROCESSED_DIR / "cached_drug_embeddings.pt"
    out_cell_path = PROCESSED_DIR / "cached_cell_embeddings.pt"

    torch.save(drug_embeddings, out_drug_path)
    torch.save(cell_embeddings, out_cell_path)

    print(f"Saved drug embeddings to: {out_drug_path}")
    print(f"Saved cell line embeddings to: {out_cell_path}")
    print("Embedding caching complete.")


if __name__ == "__main__":
    main()
