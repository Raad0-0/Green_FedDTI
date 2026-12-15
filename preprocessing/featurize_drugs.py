from pathlib import Path
import pandas as pd
import torch
from torch_geometric.data import Data
from rdkit import Chem
from rdkit.Chem import rdchem

PROCESSED_DIR = Path("data/processed")

def atom_to_feature_vector(atom):
    hybridization_list = [
        rdchem.HybridizationType.SP,
        rdchem.HybridizationType.SP2,
        rdchem.HybridizationType.SP3,
        rdchem.HybridizationType.SP3D,
        rdchem.HybridizationType.SP3D2
    ]
    hyb_idx = hybridization_list.index(atom.GetHybridization()) if atom.GetHybridization() in hybridization_list else 5

    return [
        atom.GetAtomicNum(),
        atom.GetTotalDegree(),
        atom.GetFormalCharge(),
        hyb_idx,
        1 if atom.GetIsAromatic() else 0,
        atom.GetTotalNumHs(),
        atom.GetNumRadicalElectrons(),
        atom.GetImplicitValence(),
        int(atom.GetChiralTag())
    ]

def bond_to_feature_vector(bond):
    bond_types = [
        rdchem.BondType.SINGLE,
        rdchem.BondType.DOUBLE,
        rdchem.BondType.TRIPLE,
        rdchem.BondType.AROMATIC
    ]
    btype_idx = bond_types.index(bond.GetBondType()) if bond.GetBondType() in bond_types else 4

    return [
        btype_idx,
        1 if bond.GetIsConjugated() else 0,
        1 if bond.IsInRing() else 0
    ]

def smiles_to_graph(smiles_str):
    mol = Chem.MolFromSmiles(smiles_str)
    if mol is None:
        return None

    atom_features = [atom_to_feature_vector(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(atom_features, dtype=torch.float)

    edge_indices = []
    edge_features = []

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        b_feat = bond_to_feature_vector(bond)

        # Bidirectional graph edges
        edge_indices.extend([[i, j], [j, i]])
        edge_features.extend([b_feat, b_feat])

    if len(edge_indices) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 3), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

def run():
    csv_path = PROCESSED_DIR / "gdsc_smiles_master.csv"
    if not csv_path.exists():
        print(f"[ERROR] {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    drug_graphs = {}
    failed = []

    for _, row in df.iterrows():
        did = int(row["DRUG_ID"])
        smi = str(row["SMILES"])
        g = smiles_to_graph(smi)
        if g is not None and g.num_nodes > 0:
            drug_graphs[did] = g
        else:
            failed.append((did, row["DRUG_NAME"], smi))

    out_path = PROCESSED_DIR / "drug_graphs.pt"
    torch.save(drug_graphs, out_path)

    print(f"Featurized {len(drug_graphs)} / {len(df)} drug molecules.")
    print(f"Serialized molecular graphs to: {out_path}")
    if failed:
        print(f"Failed compounds ({len(failed)}): {failed}")

    # Inspect a representative sample (Erlotinib, DRUG_ID=1)
    sample_id = 1 if 1 in drug_graphs else list(drug_graphs.keys())[0]
    sample_graph = drug_graphs[sample_id]
    print(f"\nSample Graph Check (DRUG_ID = {sample_id}):")
    print(f"  Nodes (Atoms): {sample_graph.num_nodes}")
    print(f"  Node Feature Dim: {sample_graph.x.shape[1]}")
    print(f"  Edges (Directed Bonds): {sample_graph.edge_index.shape[1]}")

if __name__ == "__main__":
    run()