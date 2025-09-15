# Steganography in IoT — Integrated Pipeline

Short description: A self-contained pipeline to generate steganographic samples from an IoT tabular dataset, train baseline detectors (PyTorch MLP and RandomForest), and export metrics and visualizations. Runs fully offline with a provided CSV.

## Features
- Create stego samples by embedding multi-bit messages across numeric features
- Multiple knobs: fraction of stego samples, bits per sample, magnitude, feature selection
- Train and compare PyTorch MLP and RandomForest baselines with early stopping and checkpointing
- Metrics: accuracy, ROC-AUC, confusion matrix, classification report
- Plots: ROC curves, confusion matrix heatmap, RF feature importances, t-SNE
- Saves generated dataset and best models under `stego_output/`

## Requirements
- Python 3.9+
- pip packages: numpy, pandas, scikit-learn, torch, seaborn, matplotlib, joblib

Quick install:
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install numpy pandas scikit-learn torch seaborn matplotlib joblib
```

## Dataset
- Place your IoT CSV in this folder and pass its path with `--csv`, or name it `iot.csv` in the working directory.
- Optional: If you already have local MNIST via `torchvision.datasets.MNIST`, you can use its labels as a message source with `--mnist`.

## Usage
Run the main pipeline:
```bash
python main.py --csv ./RT_IOT2022.csv
```
Optional flags:
- `--csv <path>`: Path to IoT CSV (default looks for `iot.csv`)
- `--out <dir>`: Output directory (default: `./stego_output`)
- `--mnist`: Use local MNIST labels as message source if available

## Outputs
Generated under `stego_output/`:
- `stego_iot_dataset.csv` — combined normal+stego dataset with `stego_label`
- Models: `best_mlp.pth`, `final_mlp.pth`, `rf_model.joblib`, `feature_scaler.joblib`
- Plots: `roc_mlp.png`, `roc_rf.png`, `cm_mlp.png`, `rf_feature_importances.png`, `tsne.png`

## Notes
- If MNIST is not locally available, the script falls back to random message bits.
- You can edit high-level parameters at the top of `main.py` in the `CONFIG` dict.

## License
MIT (add your preferred license)
