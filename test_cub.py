# test_cub.py
import os, random, torch, numpy as np
from PIL import Image
from torchvision import datasets, transforms
from tqdm import tqdm
import torch.optim as optim

from config import CFG
from utils import set_seed, accuracy
from model import MetaMobileNet
from maml import MAMLTrainer


def prepare_cub(root="/mnt/DATA1/vivekananda/cub_data/CUB_200_2011", image_size=84):
    transform = transforms.Compose([
        transforms.RandAugment(),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(root=os.path.join(root, "images"), transform=transform)
    class_to_indices = {}
    for idx, (img_path, label) in enumerate(ds.imgs):
        class_to_indices.setdefault(label, []).append(idx)
    return ds, class_to_indices


def sample_cub_task(ds, class_to_indices, n_way=10, k_shot=1, q_query=10):
    chosen_classes = random.sample(list(class_to_indices.keys()), n_way)
    support_x, support_y, query_x, query_y = [], [], [], []
    for i, cls in enumerate(chosen_classes):
        idxs = random.sample(class_to_indices[cls], k_shot + q_query)
        for j, idx in enumerate(idxs):
            img, _ = ds[idx]
            if j < k_shot:
                support_x.append(img)
                support_y.append(i)
            else:
                query_x.append(img)
                query_y.append(i)
    return (
        torch.stack(support_x),
        torch.tensor(support_y),
        torch.stack(query_x),
        torch.tensor(query_y),
    )


def adapt_and_eval_once(trainer, support_x, support_y, query_x, query_y, inner_steps, inner_lr):
    """Manual adaptation and evaluation (no higher)."""
    device = trainer.device
    model = trainer.model
    loss_fn = trainer.loss_fn

    model.to(device)
    support_x, support_y = support_x.to(device), support_y.to(device)
    query_x, query_y = query_x.to(device), query_y.to(device)

    # Clone and enable gradient tracking
    fast_weights = {
        name: param.clone().detach().requires_grad_(True)
        for name, param in model.named_parameters()
    }

    # Inner-loop adaptation
    for _ in range(inner_steps):
        logits = trainer.forward_with_weights(model, support_x, fast_weights)
        loss = loss_fn(logits, support_y)

        # Compute gradients safely
        grads = torch.autograd.grad(loss, fast_weights.values(),
                                    create_graph=False, allow_unused=True)

        # Safely update parameters even if grad=None
        new_fast_weights = {}
        for (name, param), grad in zip(fast_weights.items(), grads):
            if grad is None:
                grad = torch.zeros_like(param)
            new_fast_weights[name] = param - inner_lr * grad

        fast_weights = new_fast_weights

    # Evaluate adapted model
    q_logits = trainer.forward_with_weights(model, query_x, fast_weights)
    q_loss = loss_fn(q_logits, query_y)
    q_acc = accuracy(q_logits, query_y)

    # Clean memory
    del fast_weights, grads, q_logits, new_fast_weights
    torch.cuda.empty_cache()

    return q_loss.item(), q_acc


def main():
    set_seed(CFG["seed"])
    device = CFG["device"]

    print("Preparing CUB dataset...")
    ds, class_to_indices = prepare_cub(image_size=CFG["image_size"])
    print(f"Total CUB classes: {len(class_to_indices)}")

    # Load model and trainer
    model = MetaMobileNet(num_classes=CFG["n_way"], weights=None)
    model.load_state_dict(torch.load(CFG["save_path"], map_location=device, weights_only=False))
    trainer = MAMLTrainer(model, CFG)
    model.eval()

    print(f"Evaluating on 10 random CUB classes ({CFG['n_way']}-way {CFG['k_shot']}-shot)...")
    episodes = 100

    accs = []

    for ep in tqdm(range(episodes), desc="Meta-testing on CUB"):
        sx, sy, qx, qy = sample_cub_task(
            ds, class_to_indices,
            n_way=CFG["n_way"], k_shot=CFG["k_shot"], q_query=CFG["q_query"]
        )

        q_loss, q_acc = adapt_and_eval_once(
            trainer, sx, sy, qx, qy,
            inner_steps=CFG["inner_steps_test"], inner_lr=CFG["inner_lr"]
        )
        accs.append(q_acc)

        if ep % 10 == 0:
            torch.cuda.empty_cache()

    print(f"\nMeta-test on CUB ({CFG['n_way']}-way {CFG['k_shot']}-shot):")
    print(f"Mean acc = {np.mean(accs):.2f}%")
    print(f"Std Deviation = {np.std(accs):.2f}%")


if __name__ == "__main__":
    main()
