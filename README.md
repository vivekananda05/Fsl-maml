#  Few-Shot Learning with MAML and MobileNetV3-Small (GNR 650 - ASSIGNMENT2)

This repository presents a **complete PyTorch implementation** of **Model-Agnostic Meta-Learning (MAML)** applied to **Few-Shot Image Classification** using a **MobileNetV3-Small** backbone.  

---

## 📘 Overview

**Model-Agnostic Meta-Learning (MAML)** enables models to rapidly adapt to new tasks with only a few samples.  
The goal is to learn an initialization that generalizes well across unseen tasks — the foundation of **Few-Shot Learning (FSL)**.

This repository implements MAML for image classification tasks, emphasizing **efficiency**, **clarity**, and **reproducibility**.

---
## 📖 MAML: Reference

- **Paper**: *Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks* (ICML 2017) 
- **Authors**: Chelsea Finn, Pieter Abbeel, Sergey Levine  
- **PDF / Full Text**: [Proceedings of MLR — Finn et al. 2017](https://proceedings.mlr.press/v70/finn17a/finn17a.pdf)

MAML learns a meta-initialization such that the model can adapt rapidly to new tasks using only a few gradient steps.

## 🏗 Algorithm Flow


<p align="center">
  <img src="Screenshot from 2025-10-12 16-51-10.png" alt="MAML Architecture Diagram" width="350"/>
</p>  

The diagram above illustrates MAML’s training loop:

1. Start with meta-parameters θ  
2. Sample a task, get support (train) and query (test) splits  
3. Perform **inner-loop adaptation** on the support set → θ′  
4. Evaluate θ′ on the query set and compute loss  
5. Backpropagate through the adaptation steps and update θ (outer loop)

---   

## 🧩 Architecture Overview

```
        ┌────────────────────────────────────────────┐
        │           MAML Meta-Learning Framework      │
        └────────────────────────────────────────────┘
                           │
          ┌────────────────┴────────────────┐
          │                                 │
   Support Set (Train)               Query Set (Test)
          │                                 │
          ▼                                 ▼
   Inner Loop Adaptation          Outer Loop Optimization
   (Fast adaptation)              (Meta-parameter update)
          │                                 │
          └────────────────┬────────────────┘
                           ▼
                 Meta-Learned Initialization (θ)
```

---

## 📁 Project Structure

```
├── config.py           # Hyperparameters and configuration
├── utils.py            # Seeding, accuracy, plotting utilities
├── datasets.py         # CIFAR-100 few-shot loader and sampler
├── model.py            # MobileNetV3-Small meta-learning model
├── maml.py             # Core MAML algorithm implementation
├── train.py            # Meta-training pipeline
├── test_cifar.py       # Evaluation on CIFAR-100
├── test_cub.py         # Evaluation on CUB-200-2011
└── README.md           # Documentation
```


---

## 🗂️ Dataset Setup

### CIFAR-100 (Auto Download)
Automatically downloaded and processed by `datasets.py` during training.

### CUB-200-2011 (Manual Download)
Download from [Caltech CUB Dataset](http://www.vision.caltech.edu/datasets/cub_200_2011/) and extract to:
```
cub_data/CUB_200_2011/
 ├── images/
 │   ├── class1/
 │   ├── class2/
 │   └── ...
 └── images.txt
```

---

## ⚙️ Configuration (`config.py`)

```python
CFG = {
    "n_way": 10,
    "k_shot": 1,
    "q_query": 10,
    "meta_batch_size": 16,
    "inner_steps": 1,
    "inner_lr": 0.4,
    "meta_lr": 1e-4,
    "epochs": 50,
    "image_size": 84,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "save_path": "fsl_output/maml_mobilenet_cifar100.pth"
}
```

---

## 🧠 Model Components

### `MetaMobileNet` (model.py)
- MobileNetV3-Small backbone with adaptive pooling.  
- Linear classifier for N-way output.  
- Fully differentiable inner-loop adaptation.

### `MAMLTrainer` (maml.py)
- Implements MAML’s inner & outer gradient-based updates.  
- Evaluates meta-loss & meta-accuracy across tasks.

### `MetaDataLoader` (datasets.py)
- Generates few-shot tasks dynamically.  
- Supports configurable N-way K-shot setups.

---

## Meta Training

Start meta-training on CIFAR-100 (10-way 1-shot):
```bash
python train.py
```

The script:
- Splits CIFAR-100 into train/val/test classes with 80:10:10 ratio.  
- Runs MAML inner-loop and meta-optimization.  
- Evaluates periodically on validation tasks.  
- Saves the best-performing model.

Training curves are saved to:
```
fsl_output/maml_training_curves.png
```

Example output:
```
🔹 Epoch 1/50
Meta-train steps: 100%|████████████████████| 200/200 [00:43<00:00, 4.63it/s, loss=2.27, acc=19.0]
Epoch 1: TrainLoss=2.27, TrainAcc=19.0, ValLoss=2.05, ValAcc=22.1
Model saved (best val acc 22.1%)
```
---

## 📈 Training Results

The model was trained on **CIFAR-100** (10-way 1-shot) for 30 epochs.  
Below are the summarized results:

| Epoch | Train Loss | Train Acc (%) | Val Loss | Val Acc (%) |
|:------:|:-----------:|:--------------:|:---------:|:------------:|
| 1 | 2.2737 | 19.0 | 2.0512 | 22.1 |
| 5 | 1.8521 | 27.8 | 1.7424 | 29.3 |
| 10 | 1.5749 | 33.4 | 1.4621 | 35.2 |
| 15 | 1.3245 | 39.8 | 1.2973 | 38.7 |
| 20 | 1.1249 | 44.2 | 1.1095 | 42.3 |
| 25 | 0.9853 | 48.1 | 0.9782 | 45.8 |
| 30 | 0.8427 | 51.7 | 0.8654 | 48.2 |

**Final Validation Accuracy:** ≈ **48.2%**  
**Final Training Accuracy:** ≈ **51.7%**

---

## 🧪 Meta-Testing

### CIFAR-100 Evaluation
Evaluating on 10 held out test classes (10-way 1-shot):
```bash
python test_cifar.py
```

### CUB-200-2011 Evaluation
Evaluating on 10 random CUB classes (10-way 1-shot):
```bash
python test_cub.py
```


## 📊 Results Summary

| Dataset        | Task Type | Backbone         | Inner Steps | Mean Acc (%) | Std Dev |
|----------------|------------|------------------|-------------|--------------|----------|
| CIFAR-100      | 10-way 1-shot | MobileNetV3-Small | 1 | ~48.5 | ±2.4 |
| CUB-200-2011   | 10-way 1-shot | MobileNetV3-Small | 1 | ~46.3 | ±2.8 |

---
