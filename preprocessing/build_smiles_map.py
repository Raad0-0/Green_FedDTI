from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def build_smiles_mapping():
    smiles_txt = RAW_DIR / "223drugs_pubchem_smiles.txt"
    info_txt = RAW_DIR / "anti_drug.info"
    out_csv = PROCESSED_DIR / "gdsc_smiles_master.csv"

    if not smiles_txt.exists() or not info_txt.exists():
        print(f"[ERROR] Missing files in {RAW_DIR}. Ensure both '{smiles_txt.name}' and '{info_txt.name}' are present.")
        return

    # 1. Parse CID -> SMILES mapping
    cid_to_smiles = {}
    with open(smiles_txt, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                cid_to_smiles[str(parts[0]).strip()] = parts[1].strip()

    # 2. Parse anti_drug.info using tab separation
    records = []
    with open(info_txt, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                drug_id = parts[0].strip()
                cid = parts[1].strip()
                name = parts[2].strip()
                smiles = cid_to_smiles.get(cid, None)
                records.append({
                    "DRUG_ID": int(drug_id),
                    "PUBCHEM_CID": cid,
                    "DRUG_NAME": name,
                    "SMILES": smiles
                })

    df = pd.DataFrame(records)
    valid = df.dropna(subset=["SMILES"]).drop_duplicates(subset=["DRUG_ID"])
    valid.to_csv(out_csv, index=False)

    print(f"Total drug records parsed: {len(df)}")
    print(f"Unique drugs with canonical SMILES: {len(valid)}")
    print(f"Master file saved -> {out_csv}")
    print("\nPreview:")
    print(valid.head(5))

if __name__ == "__main__":
    build_smiles_mapping()