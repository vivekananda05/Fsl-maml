# test.py
import torch
import numpy as np
from config import CFG
from utils import set_seed, accuracy
from datasets import CIFAR100FewShot
from model import MetaMobileNet
from maml import MAMLTrainer
from tqdm import tqdm


def adapt_and_eval_once(trainer, support_x, support_y, query_x, query_y, inner_steps, inner_lr):
    """
    Manual adaptation and evaluation using MAMLTrainer's methods (no higher).
    """
    device = trainer.device
    model = trainer.model
    loss_fn = trainer.loss_fn

    model.to(device)
    support_x, support_y = support_x.to(device), support_y.to(device)
    query_x, query_y = query_x.to(device), query_y.to(device)

    #  Clone and enable gradient tracking for fast weights
    fast_weights = {
        name: param.clone().detach().requires_grad_(True)
        for name, param in model.named_parameters()
    }

    # Inner loop adaptation (support set)
    for _ in range(inner_steps):
        logits = trainer.forward_with_weights(model, support_x, fast_weights)
        loss = loss_fn(logits, support_y)

        grads = torch.autograd.grad(loss, fast_weights.values(), create_graph=False, allow_unused=True)
        
        new_fast_weights = {}
        for (name, param), grad in zip(fast_weights.items(), grads):
            if grad is None:
                # replace None grad with zero tensor
                grad = torch.zeros_like(param)
            new_fast_weights[name] = param - inner_lr * grad

        fast_weights = new_fast_weights
    # Evaluate adapted model on query set (no gradient suppression)
    q_logits = trainer.forward_with_weights(model, query_x, fast_weights)
    q_loss = loss_fn(q_logits, query_y)
    q_acc = accuracy(q_logits, query_y)

    # Free memory
    del fast_weights, grads, q_logits
    torch.cuda.empty_cache()

    return q_loss.item(), q_acc


def main():
    cfg = CFG
    set_seed(cfg["seed"])
    device = cfg["device"]

    print("Preparing CIFAR100 dataset...")
    ds = CIFAR100FewShot(image_size=cfg["image_size"], seed=cfg["seed"])
    train_classes, val_classes, test_classes = ds.get_splits(
        n_train=cfg["train_classes"],
        n_val=cfg["val_classes"],
        n_test=cfg["test_classes"]
    )
    print("Using held-out test classes:", test_classes)

    # Load model and trainer
    model = MetaMobileNet(num_classes=cfg["n_way"], pretrained=False)
    model.load_state_dict(torch.load(cfg["save_path"], map_location="cpu", weights_only=False))
    trainer = MAMLTrainer(model, cfg)
    model.eval()
    print("Loaded model for meta-testing:")

    episodes = 100
    accs = []

    for ep in tqdm(range(episodes), desc="Meta-testing"):
        sx, sy, qx, qy = ds.sample_task(
            test_classes,
            n_way=cfg["n_way"],
            k_shot=cfg["k_shot"],
            q_query=cfg["q_query"]
        )

        q_loss, q_acc = adapt_and_eval_once(
            trainer, sx, sy, qx, qy,
            inner_steps=cfg["inner_steps_test"],
            inner_lr=cfg["inner_lr"]
        )
        accs.append(q_acc)

        if ep % 10 == 0:
            torch.cuda.empty_cache()

    print(f"\nMeta-test on Held-out CIFAR test classes ({CFG['n_way']}-way {CFG['k_shot']}-shot):")
    print(f"Mean Test Accuracy = {np.mean(accs):.2f}%")
    print(f"Std Deviation = {np.std(accs):.2f}%")


if __name__ == "__main__":
    main()
