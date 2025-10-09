# train.py
from config import CFG
from utils import set_seed
from datasets import CIFAR100FewShot, MetaDataLoader
from model import MetaMobileNet
from maml import MAMLTrainer

def main():
    set_seed(CFG["seed"])
    ds = CIFAR100FewShot(image_size=CFG["image_size"], seed=CFG["seed"])
    meta_loader = MetaDataLoader(ds, meta_batch_size=CFG["meta_batch_size"],
                                 n_way=CFG["n_way"], k_shot=CFG["k_shot"],
                                 q_query=CFG["q_query"])
    model = MetaMobileNet(num_classes=CFG["n_way"], pretrained=False)
    trainer = MAMLTrainer(model, CFG)
    print("Starting MAML meta-training on CIFAR100...")
    trainer.train(iter(meta_loader), epochs=CFG["epochs"], steps_per_epoch=200,
                  save_path=CFG["save_path"])

if __name__ == "__main__":
    main()
