"""Replicate the higher fixed-cap experiment with the original GP refit."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from cie_transfer import LINE_SEEDS, one

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [row for group in pool.map(one, [(k, seeds[0], None)
                                                for k,seeds in LINE_SEEDS.items()]) for row in group]
    Path("results/cie_transfer_refit_rows.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
