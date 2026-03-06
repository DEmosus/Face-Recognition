# Face Recognition with TensorFlow 2

> A complete, study-grade implementation of face recognition — from a custom triplet-loss network trained from scratch to the production-grade pre-trained FaceNet model.

---

## Project Overview

This project implements two complementary face recognition pipelines:

|                  | Part 1                            | Part 2                             |
| ---------------- | --------------------------------- | ---------------------------------- |
| **Approach**     | From scratch                      | Pre-trained FaceNet                |
| **Dataset**      | LFW (30 identities, ~967 images)  | Custom office images               |
| **Architecture** | 4-block CNN → 128-d embedding     | Inception-ResNet-V1 (22.8M params) |
| **Loss**         | Triplet loss (random + batch-all) | Pre-trained with triplet loss      |
| **LFW Accuracy** | ~50–70%                           | **99.63%**                         |

---

## Repository Structure

```
face-recognition-tf2/
│
├── face_recognition_tf2.py          # Complete runnable script (both parts)
├── README.md                        # This file
│
├── images/                          # Office employee & camera images (Part 2)
│   ├── danielle.png
│   ├── younes.jpg
│   ├── kian.jpg
│   ├── bertrand.jpg
│   ├── camera_0.jpg                 # Test: Younes at door
│   ├── camera_1.jpg                 # Test: Bertrand at door
│   ├── camera_2.jpg                 # Test: Benoit with Kian's card
│   └── ...
│
└
```

---

## Quick Start

### Part 1 — Train from Scratch

```python
# All dependencies are standard; no GPU required (though recommended)
pip install tensorflow scikit-learn matplotlib

# Run the full training script
face_recognition_tf2.ipynb
```

LFW is downloaded automatically via `sklearn.datasets.fetch_lfw_people`.

### Part 2 — Pre-trained FaceNet

```bash
# Get the pre-trained weights
pip install keras-facenet
# OR download manually from https://github.com/nyoki-mtl/keras-facenet
```

Then in the notebook or script, set:

```python
FACENET_AVAILABLE = True
WEIGHTS_DIR       = "keras-facenet-h5"
```

---

## Dependencies

| Package         | Version | Purpose                             |
| --------------- | ------- | ----------------------------------- |
| `tensorflow`    | ≥ 2.10  | Model building, training, inference |
| `numpy`         | ≥ 1.21  | Array operations                    |
| `scikit-learn`  | ≥ 1.0   | LFW dataset, train/val split        |
| `matplotlib`    | ≥ 3.5   | Visualisation                       |
| `keras-facenet` | latest  | Pre-trained weights (Part 2 only)   |

Install all at once:

```bash
pip install tensorflow numpy scikit-learn matplotlib keras-facenet
```

---

## Contents (`face_recognition.ipynb`)

The notebook is structured as deep study notes with full explanations, formulas, and runnable code.

### Part 1 — From Scratch (Sections 0–8)

| Section | Topic                                                              |
| ------- | ------------------------------------------------------------------ |
| 0       | Imports & reproducibility                                          |
| 1       | LFW dataset loading & exploration                                  |
| 2       | Preprocessing pipeline (resize, normalise, stratified split)       |
| 3       | Triplet sampling (random + PK batch-all)                           |
| 4       | Custom embedding network (4-block CNN + L2-norm)                   |
| 5       | Triplet loss (classic + batch-all vectorised)                      |
| 6       | Custom training loop (`@tf.function`, two-phase schedule)          |
| 7       | Evaluation & threshold tuning (accuracy sweep)                     |
| 8       | Identity database, face verification (1:1), face recognition (1:K) |

### Part 2 — Pre-trained FaceNet (Sections 9–12)

| Section | Topic                                                           |
| ------- | --------------------------------------------------------------- |
| 9       | FaceNet architecture & theory (Inception-ResNet-V1)             |
| 10      | Loading pre-trained model & `img_to_encoding` helper            |
| 11      | Exercise 2: `verify()` — face verification                      |
| 12      | Exercise 3: `who_is_it()` — face recognition + office door demo |

---

## Key Concepts

### Face Verification vs Face Recognition

```
Verification  (1:1)
    Input:   (image, claimed identity)
    Output:  True / False
    Example: Airport passport scan, phone unlock

Recognition  (1:K)
    Input:   (image, database of K people)
    Output:  identity name or "unknown"
    Example: Office entry system, photo tagging
```

### Triplet Loss

Given a triplet (Anchor, Positive, Negative):

```
L = mean( max(0,  ||f(A) - f(P)||²  -  ||f(A) - f(N)||²  + α ) )
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
         Push same-person pairs together, different-person pairs apart,
         by at least margin α = 0.2
```

### L2-Normalised Embeddings

All embeddings are mapped to the **unit hypersphere**:

```
f_hat(x) = f(x) / ||f(x)||_2
```

This makes distances scale-invariant and bounds them to [0, 2]. A fixed threshold τ = 0.7 works reliably for the pre-trained FaceNet model.

### One-Shot Learning

The system works with **one reference image per identity**. The embedding function learned on training identities generalises to new identities — no retraining needed to add a new person to the database.

---

## Training Details (Part 1)

| Hyperparameter | Value         | Notes                                      |
| -------------- | ------------- | ------------------------------------------ |
| Input size     | 96 × 96 × 3   | Resized from LFW's 125 × 94                |
| Embedding dim  | 128           | Same as FaceNet                            |
| Margin α       | 0.2           | Standard FaceNet value                     |
| Learning rate  | 1e-3 → 2.5e-4 | Exponential decay (halved every 300 steps) |
| Batch size     | 32            | Random phase; 8×4=32 PK phase              |
| Epochs         | 800           | 400 random + 400 batch-all                 |
| Optimiser      | Adam          | With exponential LR schedule               |

### Two-Phase Training Strategy

| Phase      | Epochs  | Method              | Why                                    |
| ---------- | ------- | ------------------- | -------------------------------------- |
| Warm-up    | 1–400   | Random triplets     | Fast convergence from random init      |
| Refinement | 401–800 | Batch-all PK mining | Harder examples, better generalisation |

---

## Results

### Part 1 (From Scratch)

- Positive pair mean distance: ~0.05–0.20 (after training)
- Negative pair mean distance: ~0.15–0.40 (after training)
- Validation top-1 accuracy: **~50–70%** (30 identities, ~800 training images)

### Part 2 (Pre-trained FaceNet)

- Threshold: 0.7
- LFW benchmark accuracy: **99.63%**
- Assignment test cases: all pass with expected distances

---

## Architecture Comparison

### Part 1 — Custom CNN

```
Input (96×96×3)
→ Conv(32) + BN + ReLU + MaxPool
→ Conv(64) + BN + ReLU + MaxPool
→ Conv(128)+ BN + ReLU + MaxPool
→ Conv(256)+ BN + ReLU
→ GlobalAveragePool
→ Dropout(0.3)
→ Dense(128, no bias)
→ L2-Normalise
Output (128,)  ||output||_2 = 1
```

~500K parameters

### Part 2 — FaceNet Inception-ResNet-V1

```
Input (160×160×3)
→ Stem (Conv + MaxPool blocks)
→ Block35 × 5  (Inception-ResNet-A, 17×17)
→ Reduction (17×17 → 8×8)
→ Block17 × 10 (Inception-ResNet-B, 8×8)
→ Reduction (8×8 → 3×3)
→ Block8  × 6  (Inception-ResNet-C, 3×3)
→ GlobalAvgPool
→ Dropout(0.2)
→ Dense(128, no bias)
→ BatchNorm(128)
Output (128,)
```

22,808,144 parameters

---

## Improvements & Extensions

1. **Face detection + alignment** — use MTCNN or RetinaFace to crop and align faces before encoding; dramatically reduces background noise
2. **Data augmentation** — random flips, brightness/contrast jitter, random crop during training
3. **ArcFace / CosFace loss** — angular margin losses that outperform triplet loss for large-scale training
4. **More reference images per identity** — average 5–10 embeddings per person for a richer prototype
5. **Approximate nearest-neighbour** — FAISS or ScaNN for databases with millions of identities
6. **Hard negative mining** — mine the hardest negative from each batch rather than using all

---

## References

1. Schroff, F., Kalenichenko, D., Philbin, J. (2015). **FaceNet: A Unified Embedding for Face Recognition and Clustering.** CVPR 2015. [arXiv:1503.03832](https://arxiv.org/abs/1503.03832)

2. Taigman, Y., Yang, M., Ranzato, M., Wolf, L. (2014). **DeepFace: Closing the gap to human-level performance in face verification.** CVPR 2014.

3. Szegedy, C. et al. (2016). **Inception-v4, Inception-ResNet and the Impact of Residual Connections on Learning.**

4. Deng, J. et al. (2018). **ArcFace: Additive Angular Margin Loss for Deep Face Recognition.** [arXiv:1801.07698](https://arxiv.org/abs/1801.07698)

5. Keras-FaceNet implementation: https://github.com/nyoki-mtl/keras-facenet

6. LFW Dataset: http://vis-www.cs.umass.edu/lfw/

7. deeplearning.ai Face Recognition Assignment: https://www.deeplearning.ai/courses/deep-learning-specialization/

---

## License

This project is for educational purposes. The LFW dataset is distributed under its own terms (see http://vis-www.cs.umass.edu/lfw/). The keras-facenet weights are subject to their respective license.
