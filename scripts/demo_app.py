"""Start the demo app (same as `python -m demoapp`, from any working directory).

  python scripts/demo_app.py
  python scripts/demo_app.py --family tunnel_patrol --seed 1000000 --sensor sphere10 --model v1
"""
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demoapp.__main__ import main  # noqa: E402

if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
