from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

def run_alignment():
    # 1. Load the master drug SMILES mapping
    smiles_file = PROCESSED_DIR / "gdsc_smiles_master.csv"
    if not smiles_file.exists():
        print(f"[ERROR] {smiles_file} not found. Run build_smiles_map.py first.")
        return
    df_drugs = pd.read_csv(smiles_file)
    valid_drug_ids = set(df_drugs["DRUG_ID"].unique())
    print(f"Master Drug Count: {len(valid_drug_ids)}")

    # 2. Load miRNA cell lines (first column is ModelID / ACH-XXXXXX)
    df_mirna = pd.read_csv(RAW_DIR / "CCLE_miRNA_MIMAT.csv", usecols=[0])
    mirna_models = set(df_mirna.iloc[:, 0].dropna().unique())
    print(f"miRNA Cell Line Count (ModelID): {len(mirna_models)}")

    # 3. Load Model.csv for mapping ModelID -> SangerModelID -> OncotreeLineage
    df_model = pd.read_csv(RAW_DIR / "Model.csv", low_memory=False)
    # Filter to models present in miRNA
    df_model_sub = df_model[df_model["ModelID"].isin(mirna_models)].copy()
    print(f"Models matched in Model.csv: {len(df_model_sub)}")

    # Build lookup: SangerModelID -> (ModelID, OncotreeLineage)
    sanger_map = {}
    for _, row in df_model_sub.dropna(subset=["SangerModelID"]).iterrows():
        sid = str(row["SangerModelID"]).strip()
        mid = str(row["ModelID"]).strip()
        lineage = str(row["OncotreeLineage"]).strip() if pd.notna(row["OncotreeLineage"]) else "Unknown"
        sanger_map[sid] = {"ModelID": mid, "Lineage": lineage}

    # 4. Process GDSC1 & GDSC2 response pairs
    g1_path = RAW_DIR / "GDSC1_fitted_dose_response_27Oct23.xlsx.csv"
    if not g1_path.exists():
        g1_path = RAW_DIR / "GDSC1_fitted_dose_response_27Oct23.csv"
    g2_path = RAW_DIR / "GDSC2_fitted_dose_response_27Oct23.csv"

    print("\nAligning dose-response tables...")
    for label, path in [("GDSC1", g1_path), ("GDSC2", g2_path)]:
        if not path.exists():
            print(f"[MISSING] {label} at {path}")
            continue
        df_resp = pd.read_csv(path, usecols=["SANGER_MODEL_ID", "DRUG_ID", "LN_IC50"], low_memory=False)
        
        # Filter to valid drugs and known cell lines
        mask_drug = df_resp["DRUG_ID"].isin(valid_drug_ids)
        mask_cell = df_resp["SANGER_MODEL_ID"].astype(str).isin(sanger_map)
        valid = df_resp[mask_drug & mask_cell].dropna(subset=["LN_IC50"]).copy()
        
        valid["ModelID"] = valid["SANGER_MODEL_ID"].astype(str).map(lambda sid: sanger_map[sid]["ModelID"])
        valid["Lineage"] = valid["SANGER_MODEL_ID"].astype(str).map(lambda sid: sanger_map[sid]["Lineage"])
        
        print(f"\n[{label} Triplet Summary]")
        print(f"Total raw pairs: {len(df_resp)}")
        print(f"Matched valid triplets: {len(valid)}")
        print(f"Unique drugs: {valid['DRUG_ID'].nunique()}")
        print(f"Unique cell lines: {valid['ModelID'].nunique()}")
        
        top_lineages = valid["Lineage"].value_counts().head(6)
        print("Top 6 Lineages by sample count:")
        for lin, cnt in top_lineages.items():
            print(f"  - {lin}: {cnt} samples")

if __name__ == "__main__":
    run_alignment()