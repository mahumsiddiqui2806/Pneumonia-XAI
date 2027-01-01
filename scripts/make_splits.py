import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splits import make_splits

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="folder containing train/ val/ test/ (Kaggle chest_xray)")
make_splits(ap.parse_args().data)
