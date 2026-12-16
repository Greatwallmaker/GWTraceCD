"""CLI Entrypoint for Unified 4-Family Linear Change Detection Evaluation (GW3633 & WRCD)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from walltopocd.utils.eval_metrics import main

if __name__ == "__main__":
    main()
