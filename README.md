# CS231n Project: ISIC 2019 Skin Lesion Classification

Multi-class skin lesion classification on the [ISIC 2019](https://challenge.isic-archive.com/data/#2019) dataset, comparing **EfficientNet-B4** and **ViT-B/16** with focal loss, class balancing, and Grad-CAM analysis.

## Project structure

```
├── data/
│   ├── isic2019_ground_truth.csv   # labels
│   ├── splits/                     # train/val/test splits + class weights
│   └── eda_outputs/                  # EDA figures and audit files
├── data_pipeline.py                # Dataset, augmentations, DataLoaders
├── focal_loss.py                   # Focal loss implementation
├── train_efficientnet.py           # EfficientNet-B4 training
├── train_vit.py                    # ViT-B/16 training
├── eval_test.py                    # Test-set evaluation
├── modal_setup.py                  # Upload dataset to Modal volume
├── modal_pipeline.py               # Modal smoke tests
├── run_pipeline.sh                 # Local data pipeline runner
├── figures/                        # Result visualizations
├── local_outputs/                  # Training/eval JSON and CSV outputs
└── *.ipynb                         # EDA and analysis notebooks
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Download the ISIC 2019 dataset from the [official challenge page](https://challenge.isic-archive.com/data/#2019) and place images in:

```
data/isic2019_images/
```

Run `isic2019_data.ipynb` to generate splits, class weights, and EDA outputs. For cloud training, use `modal_setup.py` to upload data to a Modal volume.

## Training

```bash
# EfficientNet-B4
python train_efficientnet.py

# ViT-B/16
python train_vit.py
```

Model checkpoints are saved locally under `local_checkpoints/` (not tracked in git due to size).

## Evaluation

```bash
python eval_test.py
```

## Notebooks

| Notebook | Description |
|---|---|
| `isic2019_data.ipynb` | Data download, EDA, and split generation |
| `analysis_enb4.ipynb` | EfficientNet analysis |
| `analysis_vit.ipynb` | ViT analysis |
| `additional_analysis.ipynb` | Supplementary experiments |
| `final_analysis.ipynb` | Final results and comparisons |
