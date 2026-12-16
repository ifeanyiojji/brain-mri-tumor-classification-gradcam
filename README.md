# Leakage-Aware Brain MRI Tumor Classification and Grad-CAM Failure Mode Analysis

![Confusion matrix](confusion_matrix.png)

This project evaluates a PyTorch brain MRI tumor classifier while explicitly addressing a common source of inflated performance: duplicate and near-identical images across data splits. It also uses Grad-CAM to inspect where the model focuses and to identify visually plausible success and failure cases.

## Project Contents

- `Leakage_Aware_Brain_MRI_Tumor_Classification_and_Grad_CAM_Failure_Mode_Analysis.ipynb` - reproducible training, evaluation, and explainability notebook
- `best_model.pth` - saved PyTorch state dictionary for the best validation macro-F1 checkpoint
- `confusion_matrix.png` - test-set confusion matrix
- `roc_curves.png` - multiclass one-vs-rest ROC curves
- `gradcam_analysis.png` - Grad-CAM success and failure-mode diagnostic

## Dataset

The notebook attempts to download the **Brain Tumor MRI Dataset** with `kagglehub`. If the Kaggle download is unavailable, it creates a small structural synthetic fallback dataset for demonstration purposes.

The default classes are:

- Glioma
- Meningioma
- Pituitary
- No Tumor

## Leak Prevention

Before splitting the data, the notebook:

1. Recursively registers image paths by class.
2. Calculates an MD5 hash for every image.
3. Removes duplicate files and reports duplicate counts.
4. Creates a deterministic 80/20 train-validation split with seed 42.
5. Keeps the downloaded testing split independent of the training pool.

This prevents identical images from appearing in both training and evaluation sets. Hash-based deduplicaton should be used alongside cross-validation or patient/study-level grouping when those identifiers are available.

## Model and Evaluation

- Backbone: ResNet-18
- Optimizer: AdamW, learning rate `1e-4`, weight decay `1e-2`
- Training epochs: 10
- Selection metric: validation macro-F1
- Evaluation: confusion matrix, sensitivity, specificity, one-vs-rest ROC-AUC
- Explainability: custom hook-based Grad-CAM targeting the final ResNet convolutional block

## Run the Notebook

The notebook is designed for Google Colab or a local Jupyter environment.

```bash
pip install torch torchvision torchaudio
pip install kagglehub opencv-python numpy pandas matplotlib seaborn scikit-learn tqdm pillow
jupyter notebook
```

Open the notebook and run the cells sequentially. GPU support is optional but recommended. Mixed-precision training is enabled when CUDA is available.

To reproduce the Kaggle-backed dataset locally, configure Kaggle access before running:

```bash
pip install kagglehub
```

## Clinical Interpretation

The Grad-CAM maps are diagnostic aids, not a substitute for radiologist review or clinical validation. Focused activations can also reflect dataset shortcuts, scanner artifacts, or preprocessing differences. Reported figures and the saved checkpoint should therefore be validated on an external, patient-disjoint MRI cohort before clinical use.
