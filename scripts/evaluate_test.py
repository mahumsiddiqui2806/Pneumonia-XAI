"""Run ONCE after all training decisions are final."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import load_splits
from evaluate import evaluate_all

_, val, test = load_splits()
evaluate_all(val, test)
