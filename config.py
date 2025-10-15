import torch

CFG = {
    "n_way": 10,             # 10-way 
    "k_shot": 1,             # 1-shot
    "q_query": 10,           # 15 query samples per class
    "meta_batch_size": 16,   # number of tasks per meta-update
    "inner_steps_test": 50,        # number of adaptation steps for testing
    "inner_lr": 0.4,         # inner-loop learning rate
    "meta_lr": 1e-4,         # outer-loop learning rate
    "epochs": 30,            # meta-training epochs
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "image_size": 84,       # resize for MobileNet
    "seed": 42,
    "train_classes": 80,
    "val_classes": 10,
    "test_classes": 10,
    "save_path": "/mnt/DATA1/vivekananda/fsl_output/maml_mobilenet_cifar100_7.pth"
}