import json
from pathlib import Path
import pandas as pd
import pubchempy as pcp
import time

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

cache_file = PROCESSED_DIR / "smiles_cache.json"

# Load existing cache if any exists
smiles_cache = {}
if cache_file.exists():
    with open(cache_file, "r") as f:
        smiles_cache = json.load(f)

# 1. Load drug tables to get list of required drugs
df_comp = pd.read_csv(RAW_DIR / "screened_compounds_rel_8.4.csv")

# Quick dictionary of DRUG_ID -> DRUG_NAME
drugs_to_query = []
for _, row in df_comp.iterrows():
    did = str(int(row["DRUG_ID"]))
    name = str(row["DRUG_NAME"]).strip()
    synonyms = str(row["SYNONYMS"]) if pd.notna(row["SYNONYMS"]) else ""
    if did not in smiles_cache:
        drugs_to_query.append((did, name, synonyms))

print(f"Total compounds in reference: {len(df_comp)}")
print(f"Already cached: {len(smiles_cache)}")
print(f"Pending retrieval: {len(drugs_to_query)}")

# 2. Query PubChem
success_count = 0
failed = []

for idx, (did, name, syns) in enumerate(drugs_to_query):
    resolved_smiles = None
    
    # Try by primary name
    try:
        compounds = pcp.get_compounds(name, "name")
        if compounds and compounds[0].canonical_smiles:
            resolved_smiles = compounds[0].canonical_smiles
    except Exception:
        pass

    # If failed, try first clean synonym
    if not resolved_smiles and syns:
        for syn in [s.strip() for s in syns.split(",") if len(s.strip()) > 2]:
            try:
                compounds = pcp.get_compounds(syn, "name")
                if compounds and compounds[0].canonical_smiles:
                    resolved_smiles = compounds[0].canonical_smiles
                    break
            except Exception:
                continue

    if resolved_smiles:
        smiles_cache[did] = {
            "name": name,
            "smiles": resolved_smiles
        }
        success_count += 1
    else:
        failed.append((did, name))

    # Polite delay to respect NCBI limits
    time.sleep(0.2)

    # Periodic log and auto-save every 20 items or on completion
    if (idx + 1) % 20 == 0 or (idx + 1) == len(drugs_to_query):
        print(f"Progress: {idx + 1}/{len(drugs_to_query)} processed | Newly resolved: {success_count}")
        with open(cache_file, "w") as f:
            json.dump(smiles_cache, f, indent=2)

print("\n--- Retrieval Complete ---")
print(f"Total resolved in cache: {len(smiles_cache)} / {len(df_comp)}")
if failed:
    print(f"Unresolved compounds ({len(failed)}): {failed[:10]} ...")