import os
from pathlib import Path
from codecarbon import OfflineEmissionsTracker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)


def get_energy_tracker(
    experiment_name: str, country_iso_code: str = "BGD"
) -> OfflineEmissionsTracker:
    """Initializes an OfflineEmissionsTracker calibrated for physical logging."""
    return OfflineEmissionsTracker(
        country_iso_code=country_iso_code,
        output_dir=str(LOGS_DIR),
        output_file=f"emissions_{experiment_name}.csv",
        log_level="warning",
        tracking_mode="process",
    )


def smoke_test():
    import time
    import torch

    print("Running CodeCarbon smoke test on local hardware...")
    tracker = get_energy_tracker("smoke_test")
    tracker.start()

    # Simulate 3 seconds of matrix multiplications
    start_time = time.time()
    a = torch.randn(2000, 2000)
    for _ in range(50):
        _ = torch.matmul(a, a)
    wall_clock = time.time() - start_time

    emissions = tracker.stop()
    energy_kwh = tracker.final_emissions_data.energy_consumed
    energy_mwh = energy_kwh * 1e6

    print(f"Smoke test complete.")
    print(f"Wall-clock duration: {wall_clock:.2f} seconds")
    print(f"Energy consumed:     {energy_mwh:.4f} mWh ({energy_kwh:.8f} kWh)")
    print(f"Log saved to:        {LOGS_DIR / 'emissions_smoke_test.csv'}")


if __name__ == "__main__":
    smoke_test()