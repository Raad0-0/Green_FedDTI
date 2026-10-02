import os
import time
import json
from pathlib import Path
import urllib.parse
import pandas as pd
import requests

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "GreenFedDTI-Research/1.0 (Academic Research; contact: researcher@univ.edu)"
}

def get_smiles(compound_name):
    clean_name = str(compound_name).strip()
    encoded = urllib.parse.quote(clean_name)
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{encoded}/property/CanonicalSMILES/JSON"
    
    try:
        r = requests.get(url, headers=HEADERS, timeout=8)
        if r.status_code == 200:
            data = r.json()
            props = data.get("PropertyTable", {}).get("Properties", [])
            if props and "CanonicalSMILES" in props[0]:
                return props[0]["CanonicalSMILES"]
    except Exception:
        pass
    return None

def run():
    g1_path = RAW_DIR / "GDSC1_fitted_dose_response_27Oct23.xlsx.csv"
    if not g1_path.exists():
        g1_path = RAW_DIR / "GDSC1_fitted_dose_response_27Oct23.csv"
    g2_path = RAW_DIR / "GDSC2_fitted_dose_response_27Oct23.csv"

    df_g1 = pd.read_csv(g1_path, low_memory=False)
    df_g2 = pd.read_csv(g2_path, low_memory=False)

    df_comp = pd.read_csv(RAW_DIR / "screened_compounds_rel_8.4.csv")
    
    # Map drug ID to best name
    all_drugs = set(df_g1["DRUG_ID"].unique()).union(set(df_g2["DRUG_ID"].unique()))
    id_to_name = {}
    
    # First from metadata
    for _, row in df_comp.iterrows():
        did = int(row["DRUG_ID"])
        if did in all_drugs:
            id_to_name[did] = str(row["DRUG_NAME"]).strip()
            
    # Fallback from response sheets
    for df in [df_g1, df_g2]:
        for _, row in df[["DRUG_ID", "DRUG_NAME"]].drop_duplicates().iterrows():
            did = int(row["DRUG_ID"])
            if did not in id_to_name and pd.notna(row["DRUG_NAME"]):
                id_to_name[did] = str(row["DRUG_NAME"]).strip()

    cache_file = PROCESSED_DIR / "smiles_cache.json"
    smiles_cache = {}
    if cache_file.exists():
        with open(cache_file, "r") as f:
            smiles_cache = json.load(f)

    # Convert keys to int for lookup
    resolved_ids = {int(k) for k in smiles_cache.keys()}
    to_fetch = [did for did in all_drugs if did not in resolved_ids]
    
    print(f"Total unique drugs: {len(all_drugs)}")
    print(f"Already cached: {len(resolved_ids)}")
    print(f"Fetching remaining: {len(to_fetch)}")

    success = 0
    failed = []

    for idx, did in enumerate(to_fetch):
        name = id_to_name.get(did, "")
        smi = get_smiles(name)
        
        if smi:
            smiles_cache[str(did)] = {"name": name, "smiles": smi}
            success += 1
        else:
            failed.append((did, name))
            
        time.sleep(0.2)
        if (idx + 1) % 25 == 0 or (idx + 1) == len(to_fetch):
            print(f"Progress: {idx + 1}/{len(to_fetch)} (New found: {success})")
            with open(cache_file, "w") as f:
                json.dump(smiles_cache, f, indent=2)

    with open(cache_file, "w") as f:
        json.dump(smiles_cache, f, indent=2)

    print(f"\nFinal Resolution: {len(smiles_cache)} / {len(all_drugs)} resolved.")
    if failed:
        print(f"Sample unmapped ({len(failed)} total): {failed[:10]}")

if __name__ == "__main__":
    run()