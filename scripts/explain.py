import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import explain as X
from data import load_splits

_, _, test = load_splits()
model, feat = X.load()
groups = X.groups_from_predictions()
X.run_gradcam(model, feat, groups)
X.run_lime(model, groups)
X.run_masking(model, test)
