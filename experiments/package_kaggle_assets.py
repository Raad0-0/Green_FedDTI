import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

files_to_pack = [
    PROCESSED_DIR / "cached_drug_embeddings.pt",
    PROCESSED_DIR / "cached_cell_embeddings.pt",
    PROCESSED_DIR / "target_norm_stats.json",
    CHECKPOINT_DIR / "stageA_best.pt",
    SPLITS_DIR / "client_1_lung_train.csv",
    SPLITS_DIR / "client_2_lymphoid_train.csv",
    SPLITS_DIR / "client_3_breast_train.csv",
    SPLITS_DIR / "client_4_esophagus_stomach_train.csv",
    SPLITS_DIR / "stageB_other_lineages_test.csv",
]

zip_out = PROJECT_ROOT / "kaggle_assets.zip"
with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zipf:
    for f in files_to_pack:
        if f.exists():
            zipf.write(f, arcname=f.name)
            print(f"Packed: {f.name}")
        else:
            print(f"MISSING: {f}")

print(f"\nBundle created successfully at: {zip_out} ({zip_out.stat().st_size / (1024*1024):.2f} MB)")