# test.py
import torch
import numpy as np
from config import CFG
from utils import set_seed, accuracy
from datasets import CIFAR100FewShot, MetaDataLoader
from model import MetaMobileNet
import higher
import torch.optim as optim
from tqdm import tqdm

def adapt_and_eval_once(model, device, support_x, support_y, query_x, query_y, inner_steps, inner_lr):
    model.to(device)
    support_x = support_x.to(device); support_y = support_y.to(device)
    query_x = query_x.to(device); query_y = query_y.to(device)
    inner_opt = optim.SGD(model.parameters(), lr=inner_lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    with higher.innerloop_ctx(model, inner_opt, copy_initial_weights=True) as (fmodel, diffopt):
        for _ in range(inner_steps):
            s_logits = fmodel(support_x)
            s_loss = loss_fn(s_logits, support_y)
            diffopt.step(s_loss)
        q_logits = fmodel(query_x)
        q_loss = loss_fn(q_logits, query_y)
        q_acc = accuracy(q_logits.detach(), query_y.detach())
    return q_loss.item(), q_acc

def main():
    cfg = CFG
    set_seed(cfg["seed"])
    device = cfg["device"]

    ds = CIFAR100FewShot(image_size=cfg["image_size"], seed=cfg["seed"])
    train_classes, val_classes, test_classes = ds.get_splits(n_train=cfg["train_classes"],
                                                             n_val=cfg["val_classes"],
                                                             n_test=cfg["test_classes"])
    print("Using test classes (held-out):", test_classes)

    # Create model matching training n_way
    model = MetaMobileNet(num_classes=cfg["n_way"], pretrained=False)
    model.load_state_dict(torch.load(cfg["save_path"], map_location="cpu"))
    model.to(device)
    model.eval()
    print("Loaded model for meta-testing.")

    # We'll run many episodes and average accuracy
    episodes = 200
    accs = []
    for ep in tqdm(range(episodes)):
        # sample one 10-way 1-shot task from test_classes
        sx, sy, qx, qy = ds.sample_task(test_classes, n_way=cfg["n_way"], k_shot=cfg["k_shot"], q_query=cfg["q_query"])
        _, q_acc = adapt_and_eval_once(model, device, sx, sy, qx, qy, inner_steps=cfg["inner_steps"], inner_lr=cfg["inner_lr"])
        accs.append(q_acc)
    print(f"Meta-test over {episodes} episodes: mean acc = {np.mean(accs):.2f}%, std = {np.std(accs):.2f}%")

if __name__ == "__main__":
    main()
