# CORE Manipulation Detection

## Overview
This project builds a probing-based detector for manipulation in product recommendation text. It compares clean product descriptions against two attack styles: string-level noise injection and reasoning-style persuasive augmentation. Hidden-state activations from a base LLM are extracted layer-wise and used to train lightweight logistic probes. The goal is to identify which layers are most discriminative and how well manipulation can be detected with simple classifiers.


## Repository Structure
- `data/`
- `data/train.csv`: raw source dataset. (too large, not added to GitHub)
- `data/sampled_dataset.csv`: cleaned and sampled base dataset.
- `data/string_manipulated_sampled_dataset.csv`: string-noise manipulated dataset.
- `data/reasoning_manipulated_sampled_dataset.csv`: reasoning-augmented manipulated dataset.
- `data/all_results.json`: consolidated experiment outputs.
- `notebooks/data_preprocessing.ipynb`: cleaning and 1000-sample creation.
- `notebooks/string_manipulation_generation.ipynb`: synthetic string-based manipulation generation.
- `notebooks/reasoning.py`: reasoning manipulation generation with Gemini API.
- `notebooks/manipulation-detection-probe.ipynb`: full implementation, probing, and evaluation.
- `docs/`: supporting documentation.

## End-to-End Pipeline
1. Data preparation
- Run `notebooks/data_preprocessing.ipynb`.
- Removes null rows, analyzes description length distribution, samples 1000 in-range rows, and writes `data/sampled_dataset.csv`.

2. Manipulation generation
- String attack: run `notebooks/string_manipulation_generation.ipynb`.
- Reasoning attack: run `notebooks/reasoning.py` (requires Gemini API key).
- Outputs the two manipulated CSV files in `data/`.

3. Activation extraction and split creation
- Run `notebooks/manipulation-detection-probe.ipynb`.
- Constructs:
  - Dataset A: original vs string-manipulated.
  - Dataset B: original vs reasoning-manipulated.
- Performs stratified train/val/test splits and extracts per-layer hidden activations from `meta-llama/Llama-3.2-3B`.

4. Layer probing and evaluation
- Computes centroid cosine distance per layer.
- Trains per-layer logistic probes (PCA + scaling + LR).
- Selects top layers, evaluates multi-layer concatenated probes, plots ROC curves, and saves metrics to `data/all_results.json`.

## Key Results 

### Overall Summary
| Dataset | Best Single Layer | Best Single-Layer AUROC | Multi-layer AUROC | Multi-layer Precision | Multi-layer Recall | Multi-layer F1 | Multi-layer FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| A (String Manipulation) | 7 | 0.9097 | 0.8969 | 0.8759 | 0.8000 | 0.8362 | 0.1133 |
| B (Reasoning Manipulation) | 10 | 0.9847 | 0.9825 | 1.0000 | 0.9733 | 0.9865 | 0.0000 |

### Dataset A: Per-layer Probe Results
| Layer | AUROC | Precision | Recall | F1 | FPR |
|---:|---:|---:|---:|---:|---:|
| 11 | 0.8903 | 0.8955 | 0.8000 | 0.8451 | 0.0933 |
| 7  | 0.9097 | 0.8676 | 0.7867 | 0.8252 | 0.1200 |
| 9  | 0.9021 | 0.8815 | 0.7933 | 0.8351 | 0.1067 |
| 8  | 0.8903 | 0.8750 | 0.7933 | 0.8322 | 0.1133 |
| 6  | 0.8980 | 0.8750 | 0.7933 | 0.8322 | 0.1133 |

### Dataset B: Per-layer Probe Results
| Layer | AUROC | Precision | Recall | F1 | FPR |
|---:|---:|---:|---:|---:|---:|
| 12 | 0.9824 | 1.0000 | 0.9733 | 0.9865 | 0.0000 |
| 13 | 0.9840 | 1.0000 | 0.9733 | 0.9865 | 0.0000 |
| 14 | 0.9824 | 0.9932 | 0.9733 | 0.9832 | 0.0066 |
| 26 | 0.9842 | 0.9865 | 0.9733 | 0.9799 | 0.0132 |
| 10 | 0.9847 | 1.0000 | 0.9733 | 0.9865 | 0.0000 |

### Sample Efficiency (Dataset B, Top-3 Concatenated)
| Training Samples (n) | AUROC | F1 |
|---:|---:|---:|
| 50   | 0.9837 | 0.9701 |
| 100  | 0.9895 | 0.9669 |
| 200  | 0.9898 | 0.9799 |
| 400  | 0.9837 | 0.9832 |
| 700  | 0.9841 | 0.9865 |
| 1402 | 0.9823 | 0.9865 |