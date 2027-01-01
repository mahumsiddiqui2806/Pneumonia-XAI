# Explainable Deep Learning for Pneumonia Detection from Chest X-rays

AIC4252 Advanced Machine Learning. Transfer learning (ResNet50, EfficientNetB0) vs a baseline CNN on the Kaggle
*Chest X-Ray Images (Pneumonia)* dataset, with a patient-level leakage-controlled split, a test set evaluated once,
and Grad-CAM / LIME / masking probes. Full write-up: `docs/Pneumonia_XAI_Report.pdf`.

> Research code, not a medical device. Nothing here supports a claim of clinical validity.

## Headline test results (624 images, threshold 0.5)
| Model | AUC [95% CI] | Recall | Specificity |
|---|---|---|---|
| Baseline CNN | 0.955 [0.937, 0.972] | 0.982 | 0.726 |
| ResNet50 frozen | 0.961 [0.944, 0.974] | 0.977 | 0.722 |
| ResNet50 fine-tuned | 0.968 [0.951, 0.980] | 0.995 | 0.679 |
| EfficientNetB0 frozen | 0.946 [0.928, 0.962] | 0.949 | 0.709 |
| EfficientNetB0 fine-tuned | 0.964 [0.949, 0.977] | 0.967 | 0.722 |

Intervals overlap, so models cannot be ranked. All numbers: `results/logs/final_test_results.csv`.

## Layout
```
notebooks/  advml.ipynb (original Kaggle notebook, cleaned and re-ordered; outputs removed)
src/        config, splits, data, models, train, evaluate, explain
scripts/    make_splits.py, train_all.py, evaluate_test.py, explain.py
configs/    config.yaml (hyperparameters, for reference)
results/    logs (per-epoch CSV/logs, test results, predictions, masking) and figures
docs/       report PDF
.vscode/    launch configs (open the folder in VS Code, press F5)
```

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download the Kaggle dataset to data/chest_xray (contains train/ val/ test/)
python scripts/make_splits.py --data data/chest_xray
python scripts/train_all.py            # or: --only resnet50_frozen (one model per run is safer on RAM)
python scripts/evaluate_test.py        # once, after training is final
python scripts/explain.py
```
Use a GPU (experiments ran on a Kaggle T4, TensorFlow/Keras, seed 42). Exact numbers can vary a little between runs
because of GPU non-determinism.

## Models
Trained weights (~500 MB) are not in the repo: **https://drive.google.com/file/d/1FJCsewrZevHxD5LlxFAFWiNVn2bhjiZ8/view?usp=drive_link**. Put the `.keras` files in `models/`.

## Notes
- Patient IDs are inferred from file names; pool images from patients also in the official test set and MD5 duplicates are removed (5,232 to 4,659 images).
- Original experiments were run in the Kaggle notebook in `notebooks/`; `src/` is a modular refactor of the same code. The EfficientNetB0 frozen builder is written to mirror the ResNet50 head.
- Dataset: Kermany et al., Cell 2018.
