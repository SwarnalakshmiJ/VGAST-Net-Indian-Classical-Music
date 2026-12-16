# VGAST-Net: Indian Classical Music Instrument and Emotion Recognition

Implementation, experimental resources, data manifest, and results for the research paper:

**VGAST-Net: Clip-Level Audio Spectrogram Transformer Reasoning for Indian Classical Music Instrument and Emotion Recognition with an Evaluation of Conditional VAE-GAN Augmentation**

## Overview

VGAST-Net is a deep learning framework designed to recognise musical instruments and the emotions conveyed by Indian classical instrumental recordings.

The framework identifies four instruments:

- Flute
- Tabla
- Veena
- Violin

It also classifies four emotion categories:

- Calm
- Happy
- Relax
- Sad

Each audio recording is resampled to 16 kHz, normalised, trimmed, and represented using five overlapping 10-second log-Mel spectrogram windows.

The proposed architecture consists of:

1. **Audio Spectrogram Transformer (AST):** Extracts clip-window-level audio representations.
2. **BiLSTM:** Models temporal dependencies between spectrogram windows.
3. **Inter-window Transformer:** Captures long-range relationships between window representations.
4. **Attention Pooling:** Aggregates the most informative temporal features.
5. **Dual Classification Heads:** Predict musical instrument and emotion simultaneously.
6. **Conditional VAE-GAN Augmentation:** Generates synthetic spectrogram windows for underrepresented classes, with AST-based teacher filtering.
7. **Temperature Calibration and Five-Fold Ensemble:** Improves prediction calibration and combines model predictions.

## Repository Structure

```text
VGAST-Net-Indian-Classical-Music/
│
├── notebooks/
│   ├── 01_vgast_net_main_pipeline.ipynb
│   ├── 02_baselines_ablation_complexity_robustness.ipynb
│   └── 03_length_control_pitch_movement.ipynb
│
├── data/
│   ├── file_manifest.csv
│   ├── split_distribution.csv
│   ├── *_counts.csv
│   └── duration_by_cell.csv
│
├── results/
│   ├── main_revision/
│   │   ├── complexity/
│   │   ├── diversity/
│   │   ├── statistics/
│   │   ├── robustness/
│   │   └── tempo/
│   │
│   └── length_control_pitch/
│       ├── length_control/
│       ├── statistics/
│       └── pitch_contour/
│
└── README.md
```

### Notebook Descriptions

| Notebook | Description |
|---|---|
| `01_vgast_net_main_pipeline.ipynb` | Complete VGAST-Net implementation and main experimental results. |
| `02_baselines_ablation_complexity_robustness.ipynb` | Baseline comparisons, ablation studies, computational complexity, synthetic-data diversity, robustness, tempo analysis, and statistical tests. |
| `03_length_control_pitch_movement.ipynb` | Length-controlled evaluation using fixed 2-second segments and pitch-movement descriptors, including note transitions, contour shapes, hats, and valleys. |

## Dataset Description

The curated Indian classical instrumental music corpus contains **753 audio recordings**.

The dataset covers four musical instruments and four emotion categories.

The `data/file_manifest.csv` file contains the following information:

- Relative audio file path
- Audio format
- Original sampling frequency
- Number of channels
- Recording duration
- Instrument category
- Emotion label

The dataset follows this directory organisation:

```text
Dataset/
├── Flute/
│   ├── Calm/
│   ├── Happy/
│   ├── Relax/
│   └── Sad/
├── Tabla/
├── Veena/
└── Violin/
```

An example audio file path is:

```text
Flute/Calm/Morning Flute calm Music _1.mp3
```

**Dataset access:** The audio recordings are not included in this GitHub repository. The dataset must be obtained separately from its authorised source and attached to the Kaggle notebook.

## Experimental Setup and Reproducibility

All experiments were conducted using Kaggle with two NVIDIA Tesla T4 GPUs.

### Software and Hardware Requirements

- Platform: Kaggle Notebooks
- GPU: 2 × NVIDIA Tesla T4
- Deep Learning Framework: PyTorch
- Audio Processing: Librosa
- Pretrained Model: `MIT/ast-finetuned-audioset-10-10-0.4593`
- Internet access: Enabled for downloading pretrained model weights.

### Execution Instructions

1. Open the required Jupyter notebook (`.ipynb`) from the `notebooks/` directory.
2. Create a new Kaggle notebook and import the notebook.
3. Select GPU T4 x2 under Accelerator settings.
4. Enable Internet access to download the pretrained AST model from Hugging Face.
5. Attach the Indian classical music dataset using **Add Input → Datasets**.
6. Ensure that the dataset is available under `/kaggle/input`.
7. Execute the notebook using **Save Version → Save & Run All (Commit)**.
8. Download the generated experimental outputs from the Kaggle Output tab.

### Approximate Execution Time

| Notebook | Approximate Execution Time | Main Outputs |
|---|---|---|
| Notebook 01 | 4–4.5 hours | VGAST-Net fold models, hold-out and cross-validation results, calibration, and figures. |
| Notebook 02 | 3–3.5 hours | Baseline and ablation tables, complexity, diversity, robustness, and tempo analysis. Approximately 2.5 hours less when Notebook 01 outputs are attached. |
| Notebook 03 | 45–60 minutes | Length-controlled evaluation, pitch-movement descriptors, and statistical tests. |

Execution times are approximate and depend on the Kaggle environment and available resources.

## Data Splitting and Evaluation Protocol

A fixed random seed of 42 is used across all three notebooks.

The dataset is divided into:

- **Locked hold-out test set:** 20% (151 recordings).
- **Cross-validation pool:** Remaining 80% (602 recordings).
- **Cross-validation strategy:** Five-fold stratified cross-validation.

The same partitions are maintained across the experimental notebooks to ensure consistent evaluation.

The locked hold-out set is not used for training, teacher fitting, synthetic data generation, calibration, or threshold selection.

## Mapping of Research Results to Repository Files

| Research Component | Corresponding Repository Location |
|---|---|
| Supplementary Table 3 – Model size and inference cost | `results/main_revision/complexity/` |
| Supplementary Table 4 and Section 4.2 – Dataset statistics | `data/` |
| Section 4.5 – Synthetic-data diversity | `results/main_revision/diversity/` |
| Tables 6a and 6b – Baseline comparison and ablation | `results/main_revision/statistics/comparison_and_ablation_table.csv` |
| Supplementary Table 5 and Supplementary Figure 4 – Robustness | `results/main_revision/robustness/` |
| Supplementary Table 6 – Length-controlled evaluation | `results/length_control_pitch/length_control/` and corresponding statistics directory |
| Supplementary Table 8 – Tempo analysis | `results/main_revision/tempo/` |
| Supplementary Table 9 and Supplementary Figures 5 and 6 – Pitch-movement analysis | `results/length_control_pitch/pitch_contour/` |

## Prediction Files and Statistical Analysis

Each `predictions.zip` archive contains `.npz` files corresponding to individual models and cross-validation folds.

These files include:

- Validation indices
- Out-of-fold logits for instrument and emotion classification (`li`, `le`)
- Hold-out logits for both classification tasks (`hli`, `hle`)
- Fitted temperature parameters (`Ti`, `Te`)
- Training time
- Model parameter count

These outputs support the reproducibility of statistical analyses, including McNemar tests, Wilcoxon tests, and bootstrap analyses.

## Citation

If you use this implementation or refer to this research framework, please cite the following work:

```text
VGAST-Net: Clip-Level Audio Spectrogram Transformer Reasoning for Indian Classical Music Instrument and Emotion Recognition with an Evaluation of Conditional VAE-GAN Augmentation.
```

Please update this citation with the final publication details and DOI when available.

## License

The source code is released under the MIT License. Please refer to the `LICENSE` file for the applicable terms.

The audio recordings are not included in this repository and remain subject to the licensing and usage conditions of their respective sources.

## Contact

For questions regarding the implementation or research resources, please use the GitHub repository's Issues section.
