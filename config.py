import torch

CFG = {
    "n_way": 10,             # 10-way tasks (same for CIFAR and CUB)
    "k_shot": 1,             # 1-shot
    "q_query": 15,           # 15 query samples per class
    "meta_batch_size": 4,    # number of tasks per meta-update
    "inner_steps": 1,        # number of adaptation steps
    "inner_lr": 0.4,         # inner-loop learning rate
    "meta_lr": 1e-3,         # outer-loop learning rate
    "epochs": 30,            # meta-training epochs
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "image_size": 224,       # resize for MobileNet
    "num_workers": 4,
    "seed": 42,
    "train_classes": 80,
    "val_classes": 10,
    "test_classes": 10,
    "save_path": "/mnt/DATA1/vivekananda/fsl_project/maml_mobilenet_cifar100.pth",
    "log_interval": 50
}