# CORE Manipulation Detection

## Overview
This project builds a probing-based detector for manipulation in product recommendation text. It compares clean product descriptions against two attack styles: string-level noise injection and reasoning-style persuasive augmentation. Hidden-state activations from a base LLM are extracted layer-wise and used to train lightweight logistic probes. The goal is to identify which layers are most discriminative and how well manipulation can be detected with simple classifiers.

The source dataset is [AmazonCOREBench](https://github.com/haibojin001/AmazonCOREBench/tree/main/data), a benchmark of Amazon product descriptions designed for ranking manipulation evaluation.


## Repository Structure
- `data/`
- `data/train.csv`: raw source dataset (too large, not added to GitHub)
- `data/sampled_dataset.csv`: cleaned and sampled base dataset
- `data/string_manipulated_sampled_dataset.csv`: string-noise manipulated dataset
- `data/reasoning_manipulated_sampled_dataset.csv`: reasoning-augmented manipulated dataset
- `data/all_results.json`: consolidated experiment outputs
- `notebooks/data_preprocessing.ipynb`: cleaning and 1000-sample creation
- `notebooks/string_manipulation_generation.ipynb`: synthetic string-based manipulation generation
- `notebooks/reasoning.py`: reasoning manipulation generation with Gemini API
- `notebooks/manipulation-detection-probe.ipynb`: full implementation, probing, and evaluation
- `docs/`: supporting documentation


## End-to-End Pipeline

**1. Data preparation**

Run `notebooks/data_preprocessing.ipynb`. Removes null rows, analyzes description length distribution, samples 1000 in-range rows from AmazonCOREBench, and writes `data/sampled_dataset.csv`.

**2. Manipulation generation**

String attack: run `notebooks/string_manipulation_generation.ipynb`. Reasoning attack: run `notebooks/reasoning.py` (requires Gemini API key). Outputs the two manipulated CSV files in `data/`.

**3. Activation extraction and split creation**

Run `notebooks/manipulation-detection-probe.ipynb`. Constructs:
- Dataset A: original vs string-manipulated
- Dataset B: original vs reasoning-manipulated

Performs stratified train/val/test splits and extracts per-layer hidden activations from `meta-llama/Llama-3.2-3B`.

**4. Layer probing and evaluation**

Computes centroid cosine distance per layer. Trains per-layer logistic probes (PCA + scaling + LR). Selects top layers, evaluates multi-layer concatenated probes, plots ROC curves, and saves metrics to `data/all_results.json`.


## Key Results

### Overall Summary

| Dataset | Best Single Layer | Best Single-Layer AUROC | Multi-layer AUROC | Multi-layer Precision | Multi-layer Recall | Multi-layer F1 | Multi-layer FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| A (String Manipulation) | 14 | 0.9023 | 0.8940 | 0.9680 | 0.8067 | 0.8800 | 0.0267 |
| B (Reasoning Manipulation) | 15 | 0.9695 | 0.9599 | 0.9658 | 0.9338 | 0.9495 | 0.0331 |

### Dataset A: Per-layer Probe Results

| Layer | AUROC | Precision | Recall | F1 | FPR |
|---:|---:|---:|---:|---:|---:|
| 14 | 0.9023 | 0.9603 | 0.8067 | 0.8768 | 0.0333 |
| 13 | 0.8943 | 0.9603 | 0.8067 | 0.8768 | 0.0333 |
| 21 | 0.8867 | 0.9597 | 0.7933 | 0.8686 | 0.0333 |
| 8  | 0.8819 | 0.9918 | 0.8067 | 0.8897 | 0.0067 |
| 12 | 0.8779 | 0.9917 | 0.8000 | 0.8856 | 0.0067 |

### Dataset B: Per-layer Probe Results

| Layer | AUROC | Precision | Recall | F1 | FPR |
|---:|---:|---:|---:|---:|---:|
| 15 | 0.9695 | 0.9859 | 0.9272 | 0.9556 | 0.0132 |
| 28 | 0.9646 | 0.9726 | 0.9404 | 0.9562 | 0.0265 |
| 27 | 0.9634 | 0.9658 | 0.9338 | 0.9495 | 0.0331 |
| 26 | 0.9630 | 0.9724 | 0.9338 | 0.9527 | 0.0265 |
| 20 | 0.9577 | 0.9930 | 0.9338 | 0.9625 | 0.0066 |

### Sample Efficiency (Dataset B, Top-3 Concatenated)

| Training Samples (n) | AUROC | F1 |
|---:|---:|---:|
| 50   | 0.9578 | 0.9428 |
| 100  | 0.9714 | 0.9524 |
| 200  | 0.9662 | 0.9431 |
| 400  | 0.9566 | 0.9392 |
| 700  | 0.9597 | 0.9559 |
| 1408 | 0.9594 | 0.9595 |