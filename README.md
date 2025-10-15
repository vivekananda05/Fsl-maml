#  Few-Shot Learning with MAML and MobileNetV3-Small (GNR 650 - ASSIGNMENT2)

This repository presents a **complete PyTorch implementation** of **Model-Agnostic Meta-Learning (MAML)** applied to **Few-Shot Image Classification** using a **MobileNetV3-Small** backbone.  

---

## 📘 Overview

**Model-Agnostic Meta-Learning (MAML)** enables models to rapidly adapt to new tasks with only a few samples.  
The goal is to learn an initialization that generalizes well across unseen tasks — the foundation of **Few-Shot Learning (FSL)**.

---
## 📖 MAML

- **Paper**: *Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks* (ICML 2017) 
- **Authors**: Chelsea Finn, Pieter Abbeel, Sergey Levine  
- **PDF / Full Text**: [Proceedings of MLR — Finn et al. 2017](https://proceedings.mlr.press/v70/finn17a/finn17a.pdf)

MAML learns a meta-initialization such that the model can adapt rapidly to new tasks using only a few gradient steps.

## 🏗 Algorithm Flow


<p align="center">
  <img src="maml_reference.png" alt="MAML Architecture Diagram" width="350"/>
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
    "n_way": 10,             # 10-way 
    "k_shot": 1,             # 1-shot
    "q_query": 10,           # 15 query samples per class
    "meta_batch_size": 16,   # number of tasks per meta-update
    "inner_steps_test": 50,  # number of adaptation steps for testing
    "inner_lr": 0.4,         # inner-loop learning rate
    "meta_lr": 1e-4,         # outer-loop learning rate
    "epochs": 30,            # meta-training epochs
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "image_size": 84,        # resize for MobileNet
    "seed": 42,
    "train_classes": 80,
    "val_classes": 10,
    "test_classes": 10,
    "save_path": "/mnt/DATA1/vivekananda/fsl_output/maml_mobilenet_cifar100_7.pth"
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
fsl_output/maml_training_curves_7.png
```

Example output:
```
Epoch 16/30
Meta-train steps: 100%|██████████| 200/200 [07:09<00:00,  2.15s/it, loss=0.7237, acc=74.38]
 Epoch 16: TrainLoss=0.7915, TrainAcc=72.38, ValLoss=1.6433, ValAcc=44.95
 Model saved (best val acc 44.95%)
```
---

## 📈 Training Results

The model was trained on **CIFAR-100** (10-way 1-shot) for 30 epochs.  
Below are the summarized results:

<p align="center">
  <img src="fsl_output/maml_training_curves_7.png" alt="MAML Architecture Diagram" width="500"/>
</p> 

**Final Training Accuracy:** ≈ **77.98%**  
**Final Validation Accuracy:** ≈ **43.52%**


The maximum validation is 44.95% at 16th epoch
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
| CIFAR-100      | 10-way 1-shot | MobileNetV3-Small | 50 | 55.74 | ±7.17 |
| CUB-200-2011   | 10-way 1-shot | MobileNetV3-Small | 50 | 18.50 | ±4.73 |

---
