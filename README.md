# Construct a Custom CNN to Detect Road Sign Occlusion

Subject: Deep Learning for Data Science

## Objective
Train a multi-task CNN to classify 43 traffic sign classes and identify synthetic occlusion (0 = not occluded, 1 = occluded).

## Setup (Windows PowerShell)
Use an installed Python version compatible with TensorFlow. Open PowerShell in the extracted project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Dataset
Run `python download_dataset.py` to automatically download and extract the official archives (internet required). Alternatively, follow the manual instructions below.

Download the official GTSRB training images, test images and test ground-truth labels from https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html or https://github.com/houbensebastian/GermanTrafficSignBenchmarks . Extract all three archives into `dataset/`, retaining their internal directories. The loader searches recursively for the 43 training class folders (with their GT CSV files), test PPM images and `GT-final_test.csv`. Do not use a converted Kaggle dataset with this loader.

GTSRB has 43 classes, 39,209 original training images and 12,630 official test images. The original training set is stratified into 80% training and 20% validation (seed 42) before augmentation. Each split is doubled with one synthetic occluded copy per image. The official test split remains independent. Images are RGB, 32x32, stored as uint8 and normalized to 0–1 inside the model. Occlusions simulate leaves, mud and graffiti with colored shapes. Original image labels are preserved. Original images are treated as negative occlusion examples; their true natural occlusion status is not annotated.

## Architecture and training
Python, TensorFlow/Keras, NumPy, OpenCV, Matplotlib, scikit-learn. Shared CNN: input -> rescaling -> Conv2D(32) -> max pooling -> Conv2D(64) -> max pooling -> flatten -> Dense(128). Heads: 43-way softmax and one sigmoid. Adam, sparse categorical and binary cross-entropy, equal loss weights, batch size 32, 10 epochs.

```powershell
python train.py
python evaluate.py
```

## Results
Actual results are not available until training and evaluation have been run. `outputs/metrics.json` will contain measured sign accuracy, occlusion accuracy, precision and recall. Copy those values here after execution. The positive class is occluded; threshold = 0.5. Precision measures how many predicted occlusions are correct; recall measures how many actual synthetic occlusions are detected. Low recall could miss obstructed signs; low precision could trigger unnecessary alerts.

Outputs: `road_sign_model.keras`, `occlusion_examples.png`, `training_curves.png`, `confusion_matrix.png`, `sample_predictions.png`, `metrics.json`.

## Application and limitations
Occlusion detection could support driver alerts in a larger perception system. This model operates on cropped sign images, not full scenes. Synthetic shapes do not represent all natural occlusions; test metrics do not establish real-world driving safety. Random image-level splitting prevents duplicate augmentation leakage but related frames of the same physical sign may occur in training and validation. Real deployments need independent real-world occlusion labels and more rigorous validation.

Dataset reference: Stallkamp et al., German Traffic Sign Recognition Benchmark (GTSRB), IJCNN 2011.
