from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")

def run_inspection():
    # Handle both naming conventions if extension was appended
    g1_path = RAW_DIR / "GDSC1_fitted_dose_response_27Oct23.xlsx.csv"
    if not g1_path.exists():
        g1_path = RAW_DIR / "GDSC1_fitted_dose_response_27Oct23.csv"

    files = {
        "GDSC1 Response": g1_path,
        "GDSC2 Response": RAW_DIR / "GDSC2_fitted_dose_response_27Oct23.csv",
        "Compounds": RAW_DIR / "screened_compounds_rel_8.4.csv",
        "Cell Metadata": RAW_DIR / "Model.csv",
        "miRNA Expression": RAW_DIR / "CCLE_miRNA_MIMAT.csv"
    }

    print("=================== DATA SCHEMA CHECK ===================")
    for label, path in files.items():
        if not path.exists():
            print(f"[MISSING] {label} -> Expected at: {path}")
            continue
        
        # Read header and first 2 rows
        df = pd.read_csv(path, nrows=2, low_memory=False)
        print(f"\n[{label}] ({path.name})")
        print(f"Total Columns: {len(df.columns)}")
        print(f"First 12 Columns: {list(df.columns[:12])}")
        
        # Target identifier checks
        lower_cols = [str(c).lower() for c in df.columns]
        id_matches = [c for c in df.columns if any(k in c.lower() for k in ["cosmic", "drug", "smiles", "tissue", "mimat", "modelid"])]
        print(f"Key Identifier Columns Found: {id_matches}")

if __name__ == "__main__":
    run_inspection()