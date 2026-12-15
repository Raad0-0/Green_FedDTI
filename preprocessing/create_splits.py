import json
from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
SPLITS_DIR = PROCESSED_DIR / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "LN_IC50"
K_LINEAGES = ["Lung", "Lymphoid", "Breast", "Esophagus/Stomach"]

def make_splits():
    # 1. Load verified SMILES master table
    smiles_file = PROCESSED_DIR / "gdsc_smiles_master.csv"
    if not smiles_file.exists():
        print(f"[ERROR] {smiles_file} not found. Run build_smiles_map.py first.")
        return
    df_drugs = pd.read_csv(smiles_file)
    valid_drugs = set(df_drugs["DRUG_ID"].unique())

    # 2. Load miRNA ModelIDs
    df_mirna = pd.read_csv(RAW_DIR / "CCLE_miRNA_MIMAT.csv", usecols=[0])
    mirna_models = set(df_mirna.iloc[:, 0].dropna().unique())

    # 3. Build Model.csv identifier and lineage lookup
    df_model = pd.read_csv(RAW_DIR / "Model.csv", low_memory=False)
    df_model_sub = df_model[df_model["ModelID"].isin(mirna_models)]
    sanger_map = {}
    for _, row in df_model_sub.dropna(subset=["SangerModelID"]).iterrows():
        sid = str(row["SangerModelID"]).strip()
        mid = str(row["ModelID"]).strip()
        lin = str(row["OncotreeLineage"]).strip() if pd.notna(row["OncotreeLineage"]) else "Unknown"
        sanger_map[sid] = {"ModelID": mid, "Lineage": lin}

    # 4. Process GDSC1 (Stage A Backbone Pretraining)
    g1_path = RAW_DIR / "GDSC1_fitted_dose_response_27Oct23.xlsx.csv"
    if not g1_path.exists():
        g1_path = RAW_DIR / "GDSC1_fitted_dose_response_27Oct23.csv"

    df_g1 = pd.read_csv(g1_path, usecols=["SANGER_MODEL_ID", "DRUG_ID", TARGET_COL], low_memory=False)
    m1 = df_g1["DRUG_ID"].isin(valid_drugs) & df_g1["SANGER_MODEL_ID"].astype(str).isin(sanger_map)
    g1_clean = df_g1[m1].dropna(subset=[TARGET_COL]).copy()
    g1_clean["ModelID"] = g1_clean["SANGER_MODEL_ID"].astype(str).map(lambda s: sanger_map[s]["ModelID"])
    g1_clean["Lineage"] = g1_clean["SANGER_MODEL_ID"].astype(str).map(lambda s: sanger_map[s]["Lineage"])

    # Shuffle and split 80/10/10
    np.random.seed(42)
    shuffled_idx = np.random.permutation(len(g1_clean))
    n_train = int(0.80 * len(g1_clean))
    n_val = int(0.10 * len(g1_clean))

    g1_train = g1_clean.iloc[shuffled_idx[:n_train]].copy()
    g1_val = g1_clean.iloc[shuffled_idx[n_train:n_train + n_val]].copy()
    g1_test = g1_clean.iloc[shuffled_idx[n_train + n_val:]].copy()

    # Target normalization statistics strictly from training set
    y_mean = float(g1_train[TARGET_COL].mean())
    y_std = float(g1_train[TARGET_COL].std())

    norm_stats = {
        "target_col": TARGET_COL,
        "mean": y_mean,
        "std": y_std,
        "n_train_samples": len(g1_train)
    }
    with open(PROCESSED_DIR / "target_norm_stats.json", "w") as f:
        json.dump(norm_stats, f, indent=2)

    g1_train.to_csv(SPLITS_DIR / "stageA_train.csv", index=False)
    g1_val.to_csv(SPLITS_DIR / "stageA_val.csv", index=False)
    g1_test.to_csv(SPLITS_DIR / "stageA_test.csv", index=False)

    print(f"[Stage A / GDSC1] Saved:")
    print(f"  Train: {len(g1_train)} rows -> {SPLITS_DIR / 'stageA_train.csv'}")
    print(f"  Val:   {len(g1_val)} rows -> {SPLITS_DIR / 'stageA_val.csv'}")
    print(f"  Test:  {len(g1_test)} rows -> {SPLITS_DIR / 'stageA_test.csv'}")
    print(f"Target Normalization Stats: Mean = {y_mean:.4f}, Std = {y_std:.4f}")

    # 5. Process GDSC2 (Stage B Federated Clients)
    g2_path = RAW_DIR / "GDSC2_fitted_dose_response_27Oct23.csv"
    df_g2 = pd.read_csv(g2_path, usecols=["SANGER_MODEL_ID", "DRUG_ID", TARGET_COL], low_memory=False)
    m2 = df_g2["DRUG_ID"].isin(valid_drugs) & df_g2["SANGER_MODEL_ID"].astype(str).isin(sanger_map)
    g2_clean = df_g2[m2].dropna(subset=[TARGET_COL]).copy()
    g2_clean["ModelID"] = g2_clean["SANGER_MODEL_ID"].astype(str).map(lambda s: sanger_map[s]["ModelID"])
    g2_clean["Lineage"] = g2_clean["SANGER_MODEL_ID"].astype(str).map(lambda s: sanger_map[s]["Lineage"])

    print("\n[Stage B / GDSC2 Client Splits (K=4)]")
    for client_id, lineage in enumerate(K_LINEAGES, start=1):
        df_client = g2_clean[g2_clean["Lineage"] == lineage].copy()
        c_shuffled = df_client.sample(frac=1.0, random_state=42)
        c_split = int(0.80 * len(c_shuffled))
        c_train = c_shuffled.iloc[:c_split]
        c_test = c_shuffled.iloc[c_split:]

        slug = lineage.replace("/", "_").lower()
        c_train.to_csv(SPLITS_DIR / f"client_{client_id}_{slug}_train.csv", index=False)
        c_test.to_csv(SPLITS_DIR / f"client_{client_id}_{slug}_test.csv", index=False)
        print(f"  Client {client_id} ({lineage}): {len(c_train)} train, {len(c_test)} test")

    df_other = g2_clean[~g2_clean["Lineage"].isin(K_LINEAGES)].copy()
    df_other.to_csv(SPLITS_DIR / "stageB_other_lineages_test.csv", index=False)
    print(f"  Out-of-silo 'Other' evaluation set: {len(df_other)} samples")

if __name__ == "__main__":
    make_splits()