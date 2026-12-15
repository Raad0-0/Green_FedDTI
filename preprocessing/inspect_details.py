from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")

def inspect_details():
    g1_path = RAW_DIR / "GDSC1_fitted_dose_response_27Oct23.xlsx.csv"
    if not g1_path.exists():
        g1_path = RAW_DIR / "GDSC1_fitted_dose_response_27Oct23.csv"
    
    df_g1 = pd.read_csv(g1_path, nrows=2, low_memory=False)
    print("GDSC1 All Columns:\n", list(df_g1.columns))
    
    df_comp = pd.read_csv(RAW_DIR / "screened_compounds_rel_8.4.csv", nrows=2)
    print("\nCompounds Columns:\n", list(df_comp.columns))
    
    df_mirna = pd.read_csv(RAW_DIR / "CCLE_miRNA_MIMAT.csv", nrows=5)
    print("\nmiRNA first column name:", df_mirna.columns[0])
    print("miRNA first 5 row IDs:\n", df_mirna.iloc[:, 0].tolist())
    
    df_model = pd.read_csv(RAW_DIR / "Model.csv", nrows=2)
    print("\nModel.csv candidate mapping columns:")
    candidates = ['ModelID', 'COSMICID', 'SangerModelID', 'CellLineName', 'StrippedCellLineName', 'OncotreeLineage']
    present = [c for c in candidates if c in df_model.columns]
    print(df_model[present])

if __name__ == "__main__":
    inspect_details()