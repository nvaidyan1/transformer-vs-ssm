"""Post hoc check of the published Phase 5.3 metric with a memoryless predictor."""
import json
from pathlib import Path
import numpy as np
from src.tasks.filtering import generate, kalman

def main():
    root = Path(__file__).resolve().parents[2]
    record = json.loads((root / "results/phase5/gain.json").read_text())
    u, _, r, flag = generate("switching", record["batch"], record["seq_len"], record["heldout_seed"])
    _, gain = kalman(u[..., 0].astype(float), r)
    for i, name in enumerate(("low", "high")):
        np.testing.assert_allclose(gain[flag == i].mean(), record["kalman_gain_" + name])
    # Any two different constants with the same ordering give the same Pearson r.
    corr = np.corrcoef((1 - flag).ravel(), gain.ravel())[0, 1]
    models = [m["pearson_r"] for m in record["models"].values()]
    print(f"Flag only {corr:.5f}, {len(models)} trained models {min(models):.5f} to {max(models):.5f}")

if __name__ == "__main__":
    main()
