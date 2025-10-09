# train.py
import torch
from config import CFG
from utils import set_seed
from datasets import CIFAR100FewShot, MetaDataLoader
from model import MetaMobileNet
from maml import MAMLTrainer

def main():
    cfg = CFG
    set_seed(cfg["seed"])
    device = cfg["device"]

    print("Preparing dataset...")
    ds = CIFAR100FewShot(image_size=cfg["image_size"], seed=cfg["seed"])
    train_classes, val_classes, test_classes = ds.get_splits(n_train=cfg["train_classes"],
                                                             n_val=cfg["val_classes"],
                                                             n_test=cfg["test_classes"])
    print(f"Train classes: {len(train_classes)}, Val: {len(val_classes)}, Test: {len(test_classes)}")

    meta_loader = MetaDataLoader(ds, class_subset=train_classes,
                                 meta_batch_size=cfg["meta_batch_size"],
                                 n_way=cfg["n_way"], k_shot=cfg["k_shot"], q_query=cfg["q_query"],
                                 seed=cfg["seed"])
    # make it an infinite iterator for simplicity
    def meta_iter():
        while True:
            yield next(meta_loader)

    # model: classifier must have output = n_way
    print("Creating model...")
    model = MetaMobileNet(num_classes=cfg["n_way"], pretrained=False)

    trainer = MAMLTrainer(model, cfg, device)
    print("Start meta-training...")
    trainer.train(meta_iter(), epochs=cfg["epochs"], steps_per_epoch=200, save_path=cfg["save_path"])

if __name__ == "__main__":
    main()

