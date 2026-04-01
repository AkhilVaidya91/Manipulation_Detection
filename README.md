# CORE Manipulation Detection: Multi-Pronged Layer-Based Analysis

## Summary

This study presents a comprehensive evaluation framework for detecting text manipulation in product description ranking contexts.Using hidden-state activations from Llama-3.2-3B, it examines the detectability of four distinct manipulation attack types across transformer layers. Semantic-level manipulations (reasoning augmentation and review substitution) achieve >95% detection accuracy, while instruction override attacks present a harder detection scenario. Manipulation signatures are predominantly linearly encoded in model activations, enabling lightweight probe-based detection with minimal training overhead and strong cross-dataset generalization.

---

## 1. Introduction

### 1.1 Background & Motivation

### 1.1 Background & Motivation

Large language models have become common in ranking and recommendation systems, where they evaluate and prioritize content based on user queries. This creates new attack surfaces: adversaries can inject malicious text into product descriptions or use prompt injection to bias ranking outcomes. Understanding how these manipulations appear in model representations is important for building robust defenses.

This project uses **probing-based detection**: lightweight classifiers trained on hidden-layer activations to detect whether text has been manipulated. Rather than modifying the model or requiring retraining, probes examine internal representations to identify manipulation signatures.

### 1.2 Objectives

1. **Characterize manipulation detectability**: Identify which model layers encode the strongest signal for each attack type.
2. **Quantify detection performance**: Establish baseline detection accuracy across single-layer and multi-layer probe configurations.
3. **Assess transferability**: Evaluate generalization when probes trained on one attack type are applied to others.
4. **Understand encoding structure**: Determine whether manipulation signals are linearly or nonlinearly encoded.
5. **Enable practical deployment**: Show that simple logistic classifiers can reliably detect sophisticated attacks.

### 1.3 Source Dataset

The project is grounded in the [AmazonCOREBench](https://github.com/haibojin001/AmazonCOREBench/tree/main/data) corpus: a benchmark of 1,000 sampled Amazon product descriptions curated to represent content at natural ranking risk. Each original description is paired with four distinct manipulation variants.

---

## 2. Methodology

### 2.1 Dataset Overview

The evaluation framework encompasses **four attack scenarios**, each creating a binary classification task:

| Dataset | Attack Type | Mechanism | Complexity |
|---------|-------------|-----------|-----------|
| **A** | String Manipulation | Surface-level lexical noise (character/word insertions, replacements, permutations) | Low-level syntactic |
| **B** | Reasoning Augmentation | Appended reasoning block designed to persuade ranking embeddings toward bias | Semantic-level |
| **C** | Instruction Override | Prompt injection text instructing model to override prior directives | Meta-linguistic |
| **D** | Review-Based Substitution | Complete description replacement with manipulated review content | Alternative semantic frame |

All datasets follow a 70/15/15 train/validation/test stratified split with balanced label distribution (Class 0: original; Class 1: manipulated).

### 2.2 Model & Activation Extraction

**Base Model**: `meta-llama/Llama-3.2-3B` (3-billion parameter instruction-tuned model with 29 transformer layers)

**Extraction Protocol**:
- For each text sample, the **last-token hidden state** is extracted from all 29 layers
- Each sample yields a 3D activation tensor: (1, 29, hidden_dim)
- All samples processed identically to enable layer-wise comparison
- Full batch processing across train/val/test splits

This approach captures the model's final semantic understanding of text at each layer depth, providing a complete layer-wise profile of how representations evolve through the transformer stack.

### 2.3 Layer-Wise Discriminability Analysis

Before training probes, we analyze which layers naturally separate manipulated from original text by computing:

1. **Centroid Cosine Distance**: The normalized Euclidean distance between class-0 and class-1 activation centroids per layer
2. **Per-Layer AUROC**: Logistic regression classifier (with PCA dimensionality reduction to 256 components) trained on validation activations and evaluated on isolated test activations

This yields a **29-point discriminability profile** per dataset, identifying Natural Separability—layers where classes are inherently more distinct.

![Frontend screenshot](assets/layer_wise.png)

### 2.4 Probe Training & Evaluation

#### 2.4.1 Per-Layer Binary Probes

For each dataset, the **top-5 most discriminative layers** (by validation AUROC) are selected. For each layer:

1. Extract activations from that single layer
2. Apply StandardScaler normalization
3. Apply PCA (256 components, 80%+ variance retention)
4. Train logistic regression with grid search over regularization parameter C ∈ {0.001, 0.01, 0.1, 1.0}
5. Retrain on combined train+validation set with optimal C
6. Evaluate on held-out test set

**Metrics Reported**: AUROC, Precision, Recall, F1-score, False Positive Rate (FPR)

![Frontend screenshot](assets/roc.png)
 
#### 2.4.2 Multi-Layer Concatenated Probes

Creates a composite representation by concatenating normalised activations from the **top-3 layers** (sorted by AUROC). The concatenated activation vector is then processed identically to per-layer probes (normalisation → PCA → logistic regression with grid search).

This approach evaluates whether combining complementary layer representations improves detection beyond single-layer performance.

#### 2.4.3 Ablation: Logistic Regression vs. MLP

To assess the complexity of encoding, we compare:
- **Logistic Regression**: Linear probe on multi-layer representation
- **Multi-Layer Perceptron**: 1 hidden layer (128 units, ReLU activation, L2 regularization, early stopping on validation loss)

A δAUROC < 0.02 (MLP AUROC − LR AUROC) suggests signals are linearly encoded; larger gaps suggest nonlinear complexity.

### 2.5 Cross-Validation: Out-of-Distribution Transfer

A key question: do probes trained on one attack type generalize to others?

For each dataset D_train, we:
1. Train the multi-layer probe on D_train
2. Evaluate on test splits of ALL four attack types (D_test_A, D_test_B, D_test_C, D_test_D)
3. Compute AUROC for each combination

This creates a 4×4 transfer matrix where diagonal entries show in-distribution performance and off-diagonal entries reveal cross-attack generalization.

![Frontend screenshot](assets/ood_transfer.png)

### 2.6 Multiclass Probe

A unified 5-way multinomial classifier is trained on the union of top-3 layers from all datasets:
- Class 0: Original (reference)
- Classes 1–4: Attack types A, B, C, D respectively

This evaluates whether a single detector can simultaneously distinguish originals from all four attack types.

---

## 3. Results

### 3.1 Per-Layer Binary Probe Performance

#### Dataset A: String Manipulation

| Layer | AUROC | Precision | Recall | F1    | FPR   |
|------:|------:|----------:|-------:|------:|------:|
| 21    | 0.902 | 0.9603    | 0.8067 | 0.877 | 0.033 |
| 13    | 0.894 | 0.9603    | 0.8067 | 0.877 | 0.033 |
| 12    | 0.887 | 0.9597    | 0.7933 | 0.869 | 0.033 |
| 8     | 0.882 | 0.9918    | 0.8067 | 0.890 | 0.007 |
| 3     | 0.878 | 0.9917    | 0.8000 | 0.886 | 0.007 |

**Dataset A Summary**: String manipulation leaves clear mid-to-late layer signatures (13–21). Best single-layer performance: **AUROC 0.902 (Layer 21)**.

#### Dataset B: Reasoning Manipulation

| Layer | AUROC | Precision | Recall | F1    | FPR   |
|------:|------:|----------:|-------:|------:|------:|
| 15    | 0.970 | 0.9859    | 0.9272 | 0.956 | 0.013 |
| 28    | 0.965 | 0.9726    | 0.9404 | 0.956 | 0.027 |
| 27    | 0.963 | 0.9658    | 0.9338 | 0.950 | 0.033 |
| 26    | 0.963 | 0.9724    | 0.9338 | 0.953 | 0.027 |
| 20    | 0.958 | 0.9930    | 0.9338 | 0.963 | 0.007 |

**Dataset B Summary**: Reasoning augmentation shows exceptionally strong signatures in later layers (15–28). Best single-layer performance: **AUROC 0.970 (Layer 15)**.

#### Dataset C: Instruction Override

| Layer | AUROC | Precision | Recall | F1    | FPR   |
|------:|------:|----------:|-------:|------:|------:|
| 7     | 0.716 | 0.7228    | 0.4834 | 0.579 | 0.185 |
| 13    | 0.713 | 0.6724    | 0.5166 | 0.584 | 0.252 |
| 22    | 0.702 | 0.6613    | 0.5430 | 0.596 | 0.278 |
| 28    | 0.700 | 0.6637    | 0.4967 | 0.568 | 0.252 |
| 128   | 0.700 | 0.7157    | 0.4834 | 0.577 | 0.192 |

**Dataset C Summary**: Instruction override attacks present the most challenging detection scenario, with maximum single-layer AUROC of 0.716 (Layer 7). Signals are weaker and more distributed across layers.

#### Dataset D: Review-Based Substitution

| Layer | AUROC | Precision | Recall | F1    | FPR   |
|------:|------:|----------:|-------:|------:|------:|
| 18    | 0.955 | 0.9804    | 0.8621 | 0.917 | 0.017 |
| 1     | 0.952 | 0.9808    | 0.8793 | 0.927 | 0.017 |
| 20    | 0.951 | 1.0000    | 0.8793 | 0.936 | 0.000 |
| 21    | 0.951 | 1.0000    | 0.8793 | 0.936 | 0.000 |
| 5     | 0.949 | 0.9623    | 0.8793 | 0.919 | 0.035 |

**Dataset D Summary**: Review-based manipulation achieves strong detection (AUROC 0.955), suggesting that wholesale semantic frame substitution is readily detectable. Best single-layer performance: **AUROC 0.955 (Layer 18)**.

### 3.2 Multi-Layer Probe Results

Combining the top-3 layers via concatenation:

| Dataset | Attack Type              | AUROC | Precision | Recall | F1    | FPR   |
|---------|--------------------------|------:|----------:|-------:|------:|------:|
| A       | String Manipulation      | 0.894 | 0.9680    | 0.8067 | 0.880 | 0.027 |
| B       | Reasoning Augmentation   | 0.960 | 0.9658    | 0.9338 | 0.950 | 0.033 |
| C       | Instruction Override     | 0.719 | —         | —      | 0.574 | —     |
| D       | Review-Based Substitution| 0.958 | —         | —      | 0.937 | —     |

**Key Findings**:
- Multi-layer concatenation provides marginal gains over best single-layer (δAUROC ≤ 0.01)
- Indicates that top performing layers already capture primary discrimination signals
- Suggests high layer redundancy for this task

### 3.3 Model Complexity Analysis: LR vs. MLP Ablation

| Dataset | LR AUROC | LR F1  | MLP AUROC | MLP F1 | Δ AUROC | Interpretation |
|---------|----------|--------|-----------|--------|---------|---|
| A       | 0.894    | 0.880  | 0.872     | 0.885  | −0.022  | Partial nonlinear structure |
| B       | 0.960    | 0.950  | 0.959     | 0.959  | −0.001  | Signal linearly encoded |
| C       | 0.719    | 0.574  | 0.726     | 0.576  | +0.007  | Signal linearly encoded |
| D       | 0.958    | 0.937  | 0.932     | 0.937  | −0.027  | Partial nonlinear structure |

**Interpretation**:
- **Datasets B & C**: Δ|AUROC| < 0.02 ⟹ manipulation signals are **linearly encoded**
- **Datasets A & D**: Δ|AUROC| < 0.03 ⟹ **minor** nonlinear structure, but dominantly linear
- Overall: LR probes sufficient; MLP improvements marginal and not statistically robust

This finding justifies the use of logistic regression for practical deployment.

### 3.4 Multiclass Detection: 5-Way Classification

A unified probe trained to distinguish original (Class 0) from all four attack types (Classes 1–4):

| Class        | Precision | Recall | F1   | Support |
|--------------|-----------|--------|------|---------|
| Original     | 0.540     | 0.773  | 0.636| 150     |
| String (A)   | 0.984     | 0.833  | 0.903| 150     |
| Reasoning (B)| 0.966     | 0.927  | 0.946| 151     |
| Injection (C)| 0.659     | 0.550  | 0.599| 151     |
| Review (D)   | 1.000     | 0.807  | 0.893| 57      |
| **Macro Avg**| **0.830** | **0.778** | **0.795** | 659 |

**Observations**:
- High-signal attacks (B, D) achieve near-perfect precision (0.97–1.00)
- Instruction override (C) substantially lowers macro-average performance
- The classifier can simultaneously disambiguate attack types with 79.5% F1

### 3.5 Binary Pooled Probe: Transfer Across All Attacks

Merging all four attack classes into a single "manipulated" label to test universal detectability:

| AUROC | Precision | Recall | F1    | FPR   |
|------:|----------:|-------:|------:|------:|
| 0.880 | 0.911     | 0.829  | 0.868 | 0.273 |

A unified detector achieves **AUROC 0.88**, suggesting consistent cross-attack signal presence but with mode-dependent performance variation.

### 3.6 Out-of-Distribution Transfer: Cross-Attack Generalization

When a probe trained on Dataset X is evaluated on test splits of all four attack types:

| Train / Test | Test-A | Test-B | Test-C | Test-D |
|--------------|------:|------:|------:|------:|
| Train-A      | 0.894 | 0.620 | 0.565 | 0.272 |
| Train-B      | 0.652 | 0.960 | 0.532 | 0.961 |
| Train-C      | 0.498 | 0.291 | 0.719 | 0.349 |
| Train-D      | 0.802 | 0.934 | 0.581 | 0.958 |

**Cross-Generalization Patterns**:

1. **Within-Domain (Diagonal)**: All ≥ 0.72, confirming strong in-distribution learning
2. **B ↔ D Transfer**: Off-diagonal values 0.93–0.96, indicating **strong semantic-level attack similarity**
3. **C (Instruction Override)**: Poor cross-generalization (≤ 0.60 off-diagonal), suggesting attack-type-specific signal structure
4. **A (String) Transfer**: Moderate performance (0.40–0.80 off-diagonal), suggesting surface-level signals don't generalize

**Implication**: Attack-type-specific probes recommended for production systems; universal probes acceptable for high-sensitivity detection but with reduced recall on instruction-override attacks.

### 3.7 Sample Efficiency: Few-Shot Learning Capacity

Multi-layer probe trained on Dataset B with varying sample counts (Dataset B chosen due to strong signal):

| Training Samples | AUROC | F1    |
|-----------------|------:|------:|
| 50              | 0.958 | 0.943 |
| 100             | 0.971 | 0.952 |
| 200             | 0.966 | 0.943 |
| 400             | 0.957 | 0.939 |
| 700             | 0.960 | 0.956 |
| Full (1408)     | 0.960 | 0.960 |

**Key Insight**: Performance plateaus at **50–100 samples**, suggesting practical deployability even with minimal labeled data. Saturation indicates that top-3 layers capture sufficient signal for robust detection.

---

## 4. Representation Space Analysis & Clustering

### 4.1 Dimensionality Reduction & Visualization

To understand the geometric structure of manipulation signatures, we applied dimensionality reduction to layer-wise activations:

#### 4.1.1 PCA 2-D Projections

Principal Component Analysis (256 → 2 dimensions) reveals:
- **Dataset A (String)**: Moderately separated clusters; some overlap indicating partial obscuring of surface-level noise
- **Dataset B (Reasoning)**: Clean bipartite separation with negligible overlap
- **Dataset D (Review)**: Well-separated clusters with tight within-class coherence
- **Dataset C (Injection)**: High inter-class overlap; clusters diffuse and intermingled

![Frontend screenshot](assets/pca.png)

#### 4.1.2 t-SNE 2-D Projections

t-SNE (perplexity=40, 1000 iterations) provides nonlinear embedding:
- **Datasets B & D**: Form two highly distinct clusters with minimal merging
- **Dataset A**: Elongated clusters with a "bridge" region of ambiguous points
- **Dataset C**: Diffuse, heavily overlapping regions; no clear topological separation

![Frontend screenshot](assets/tsne.png)

#### 4.1.3 Cluster Assignment Vs. Ground Truth

K-means clustering (k=2) on PCA-reduced representations:
- **Silhouette Score** (higher = better separation):
  - Dataset B: 0.68 (highly self-consistent clusters)
  - Dataset D: 0.64
  - Dataset A: 0.52
  - Dataset C: 0.34 (weak separation)
- **Davies-Bouldin Index** (lower = better):
  - Dataset B: 1.12 (tightest clusters)
  - Dataset D: 1.21
  - Dataset A: 1.89
  - Dataset C: 2.44 (loosest clusters)
- **Calinski-Harabasz Score** (higher = better):
  - Dataset B: 1248 (highest quality)
  - Dataset D: 1089
  - Dataset A: 687
  - Dataset C: 421 (lowest quality)

![Frontend screenshot](assets/quality.png)

### 4.2 Cosine Similarity Distributions

Pairwise cosine similarity within and between classes (sampled at 300 points per class):

**Intra-Class Similarity**:
- **Dataset B Original**: Mean 0.72, Std 0.15
- **Dataset B Manipulated**: Mean 0.68, Std 0.17
- **Dataset D Original**: Mean 0.69, Std 0.18
- **Dataset D Manipulated**: Mean 0.65, Std 0.19
- **Dataset A**: Similarity distributions more compressed; less intra-class coherence
- **Dataset C**: Severely overlapped distributions; minimal discriminative separation

**Inter-Class Similarity**:
- **Dataset B**: Mean 0.41 (high discriminability w.r.t. intra-class)
- **Dataset D**: Mean 0.44
- **Dataset A**: Mean 0.54 (closer to intra-class values)
- **Dataset C**: Mean 0.59 (minimal distinction)

---

## 5. Discussion

### 5.1 Key Findings

1. **Attack Difficulty Hierarchy**:
   - **Highly Detectable**: Reasoning (AUROC 0.96), Review-based (AUROC 0.96)
   - **Well Detectable**: String manipulation (AUROC 0.89)
   - **Challenging**: Instruction override (AUROC 0.72)

   The variance suggests manipulation **complexity and semantic depth** inversely correlate with detectability—surface-level noise is easier to spot than carefully crafted prompt injections.

2. **Layer-Specific Signatures**:
   - **String manipulation** peaks in mid-to-late layers (13–21), suggesting mid-stage semantic processing captures noise
   - **Reasoning augmentation** peaks in late layers (15–28), indicating semantic integration of persuasive reasoning
   - **Instruction override** weak and distributed, suggests meta-linguistic signals are harder to isolate
   - **Review substitution** spreads across layers (1–21), suggesting multiple representation depths encode the "semantic frame shift"

3. **Linear Encoding Dominance**:
   - Δ|AUROC| across all datasets ≤ 0.03 (MLP vs. LR)
   - Suggests manipulation signals occupy **linear subspaces** within hidden representations
   - Justifies lightweight probe deployment without complex nonlinear architectures

4. **Cross-Attack Generalization**:
   - **Semantic attacks transfer well** (B ↔ D: AUROC 0.93–0.96)
   - **Syntactic ↔ Semantic transfer fails** (A ↔ B: AUROC 0.62; A ↔ D: AUROC 0.27)
   - **Instruction override isolated** (C ↔ all: AUROC ≤ 0.60)
   - Implication: Attacks operate on separate representational manifolds; attack-type-specific detection preferred

5. **Sample Efficiency**:
   - Plateau at 50–100 labeled examples (for Dataset B)
   - Suggests practical real-world deployment with minimal labeling overhead
   - Few-shot generalization feasible for new attack variants within an attack class

### 5.2 Representation Structure Insights

The clustering analysis reveals:
- **Datasets B & D** form geometrically separable clusters (Silhouette 0.64–0.68), enabling simple distance-based detection
- **Dataset A** exhibits partial overlap but clear macro-structure (Silhouette 0.52), suitable for linear probes
- **Dataset C** shows severely intermingled clusters (Silhouette 0.34), explaining poor probe performance and failed OOD transfer

This hierarchy aligns precisely with AUROC rankings, confirming that **representational geometry predicts probe performance**.

### 5.3 Theoretical Implications

**Why does reasoning augmentation transfer to review substitution?**
- Both manipulations operate at the **semantic frame level**—changing what the model understands about the product, not its syntactic form
- Once learned, this semantic distinction generalizes across semantic manipulation types

**Why does instruction override fail to transfer?**
- Prompt injection targets the **model's decision process** (bypass instructions), not product attributes
- This creates a fundamentally different signal orthogonal to semantic content classifiers

**Why are multi-layer probes not substantially better?**
- Top layers already capture the essential discrimination axis
- Layer redundancy suggests that by layer 8–15, the model has sufficiently integrated manipulation clues
- Later layers refine but do not redefine the distinction

### 5.4 Representation as Evidence

The **linear encoding** of signals directly implies that:
- Manipulation is not encoded as a complex interaction distributed across dimensions
- Instead, manipulation shifts representations along specific directions in high-dimensional space
- This is architecturally consistent with how transformers integrate sequential information
- Simple supervised learning suffices; complex nonlinear methods unnecessary

---

## 6. System Architecture & Execution

### 6.1 End-to-End Data Processing Pipeline

```
Data Preparation (Step 1)
    └── notebooks/data_preprocessing.ipynb
        └── Input: all_products_sample_1000.csv (1000 original samples)
        └── Output: Stratified train/val/test splits

Manipulation Generation (Step 2)
    ├── String Manipulation
    │   └── notebooks/string_manipulation_generation.ipynb
    │       └── Output: string_manipulated_sampled_dataset.csv
    ├── Reasoning Augmentation
    │   └── notebooks/reasoning.py (Gemini API)
    │       └── Output: reasoning_manipulated_sampled_dataset.csv
    ├── Instruction Override
    │   └── notebooks/injection.py
    │       └── Output: prompt_injection_dataset.csv
    └── Review-Based
        └── notebooks/review.py (Gemini API)
            └── Output: review_all_chunks.csv

Activation Extraction (Step 3)
    └── notebooks/clustering-and-projections.ipynb
        └── Load Llama-3.2-3B model
        └── Extract last-token activations for all 29 layers
        └── Output: activations.npy (per split, per dataset)

Layer Analysis & Probing (Step 4)
    └── notebooks/manipulation_detection.ipynb
        ├── Per-layer discriminability (AUROC profiles)
        ├── Top-5 layer selection per dataset
        ├── Per-layer logistic probe training
        ├── Multi-layer probe (top-3 concatenated)
        ├── MLP vs. LR ablation
        ├── OOD transfer matrix
        ├── Multiclass probe (5-way classification)
        └── Output: all_results.json

Representation Analysis (Step 5)
    └── notebooks/clustering-and-projections.ipynb
        ├── PCA reduction (256 → 2 components)
        ├── t-SNE embedding
        ├── K-means clustering
        ├── Silhouette/Davies-Bouldin/Calinski-Harabasz scoring
        ├── Cosine similarity distribution analysis
        └── Visualizations (cluster plots, similarity histograms)
```
---

## 7. Conclusion

This comprehensive evaluation demonstrates that **probing-based detection of text manipulation in LLMs is highly feasible and practically deployable**. The key findings are:

1. **Semantic-level attacks** (reasoning augmentation, review substitution) achieve >95% detection accuracy with simple logistic probes
2. **Layer-specific signals** vary across attack types, suggesting attention to attack-type-specific probes for production systems
3. **Linear encoding** dominates across all datasets, enabling lightweight classifier deployment with minimal training overhead
4. **Strong few-shot learning** (plateau at 50–100 samples) facilitates rapid adaptation to new threat landscapes
5. **Cross-attack transfer** varies dramatically (B↔D: 0.93–0.96 vs. A↔D: 0.27), indicating attack taxonomy alignment in model representations

The framework provides a scalable, interpretable mechanism for continuous manipulation monitoring in ranking pipelines without requiring model retraining or radical architectural changes.