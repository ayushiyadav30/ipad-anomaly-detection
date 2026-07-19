# Unsupervised Anomaly Detection in Industrial Video Inspection

A computer vision project applying **unsupervised deep learning** to detect anomalies in industrial process video, using the [IPAD dataset](https://ljf1113.github.io/IPAD_VAD/) (Industrial Process Anomaly Detection).

## Overview

This project trains a convolutional autoencoder on **normal-only** industrial video frames. At test time, frames the model reconstructs poorly (high reconstruction error) are flagged as **anomalous** — no labeled defect examples are needed during training, which is what makes this approach *unsupervised*.

## Dataset

- **Source:** [IPAD: Industrial Process Anomaly Detection Dataset](https://ljf1113.github.io/IPAD_VAD/)
- **Categories used:** `R03`, `R04` (real-world device footage)
- **Structure:** pre-extracted frames, split into `training/` (normal only) and `testing/` (normal + anomalous), with frame-level ground-truth labels in `test_label/`

## Method

1. **Frame sampling** — load pre-extracted JPEG frames per clip (128×128, RGB)
2. **Train on normal only** — a convolutional autoencoder learns to reconstruct normal-state frames
3. **Reconstruct test frames** — run the trained model on unseen test frames (mix of normal + anomalous)
4. **Score by reconstruction error** — high MSE between input and reconstruction = flagged as anomalous

## Results

**Training:** Loss converged cleanly over 15 epochs (0.0279 → 0.0032, ~88% reduction).

**Qualitative:** Frames with the highest reconstruction error show visibly different characteristics (motion blur, unusual pose) compared to typical low-error frames.

![Normal vs Anomalous](results/normal_vs_anomalous.png)

![Score Distribution](results/score_distribution.png)

**Quantitative (against ground-truth labels):**

| Metric | Value |
|---|---|
| ROC-AUC | 0.42 |
| Accuracy | 52.9% |
| Precision | 26.5% |
| Recall | 6.3% |
| F1 Score | 0.10 |

## Honest Limitations

Reconstruction error alone did not reliably separate anomalous from normal frames in this scene (AUC below the 0.5 random baseline). This is a known limitation of simple pixel-space autoencoders, which often respond more to motion/blur than semantic defects. See the notebook's final section for full discussion.

**Future work:**
- Use pretrained feature embeddings (ResNet/DINO) instead of raw pixels
- Memory-bank methods (e.g. PatchCore) for stronger anomaly separation
- Denser, motion-aware frame sampling to capture the true anomaly window
- Per-clip threshold calibration matched to the true anomaly rate

## Running it yourself

Open `IPAD_Anomaly_Detection.ipynb` in [Google Colab](https://colab.research.google.com/) (GPU runtime recommended: Runtime → Change runtime type → T4 GPU) and run all cells top to bottom. The notebook downloads the dataset automatically — no manual upload needed.

## Requirements

See `requirements.txt`. Key libraries: `torch`, `torchvision`, `opencv-python`, `scikit-learn`, `matplotlib`, `gdown`.

## Project Structure

```
.
├── IPAD_Anomaly_Detection.ipynb   # Main notebook: data loading, training, evaluation
├── requirements.txt                # Python dependencies
├── results/
│   ├── normal_vs_anomalous.png     # Qualitative comparison
│   └── score_distribution.png      # Anomaly score histogram
└── README.md
```
