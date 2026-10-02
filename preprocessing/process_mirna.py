from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

def run():
    mirna_csv = RAW_DIR / "CCLE_miRNA_MIMAT.csv"
    if not mirna_csv.exists():
        print(f"[ERROR] {mirna_csv} not found.")
        return

    print("Loading miRNA matrix...")
    df = pd.read_csv(mirna_csv)
    
    # First column is the DepMap ModelID ('ACH-XXXXXX')
    id_col = df.columns[0]
    model_ids = df[id_col].astype(str).str.strip().values
    
    # Feature matrix (734 MIMAT microRNAs)
    feature_cols = df.columns[1:]
    X = df[feature_cols].values.astype(np.float32)

    # Handle any potential NaNs by imputing with column median
    nan_count = np.isnan(X).sum()
    if nan_count > 0:
        print(f"Imputing {nan_count} missing values with feature medians...")
        col_medians = np.nanmedian(X, axis=0)
        inds = np.where(np.isnan(X))
        X[inds] = np.take(col_medians, inds[1])

    # Z-score normalization per miRNA feature across cell lines
    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0)
    feat_std[feat_std == 0.0] = 1.0  # Prevent division by zero for constant features
    X_norm = (X - feat_mean) / feat_std

    # Build dictionary mapping ModelID -> 1D torch.FloatTensor
    mirna_dict = {}
    for mid, vec in zip(model_ids, X_norm):
        mirna_dict[mid] = torch.tensor(vec, dtype=torch.float)

    out_pt = PROCESSED_DIR / "mirna_features.pt"
    torch.save(mirna_dict, out_pt)

    stats = {
        "num_cell_lines": len(mirna_dict),
        "num_features": len(feature_cols),
        "feature_names": list(feature_cols)
    }
    with open(PROCESSED_DIR / "mirna_meta.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Processed {len(mirna_dict)} cell lines with {X_norm.shape[1]} features.")
    print(f"Saved tensor lookup to: {out_pt}")
    
    # Verification check
    sample_id = model_ids[0]
    sample_vec = mirna_dict[sample_id]
    print(f"\nVerification Check ({sample_id}):")
    print(f"  Vector Shape: {sample_vec.shape}")
    print(f"  Vector Mean:  {sample_vec.mean().item():.4f}")
    print(f"  Vector Std:   {sample_vec.std().item():.4f}")

if __name__ == "__main__":
    run()