# test_cub.py
import os, random, torch, numpy as np
from PIL import Image
from torchvision import datasets, transforms
from tqdm import tqdm
import torch.optim as optim
import higher

from config import CFG
from utils import set_seed, accuracy
from model import MetaMobileNet

def prepare_cub(root="/mnt/DATA1/vivekananda/fsl_project/cub_data", image_size=224):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],
                             std=[0.229,0.224,0.225]),
    ])
    ds = datasets.ImageFolder(root=os.path.join(root, "images"), transform=transform)
    class_to_indices = {}
    for idx, (img_path, label) in enumerate(ds.imgs):
        class_to_indices.setdefault(label, []).append(idx)
    return ds, class_to_indices

def sample_cub_task(ds, class_to_indices, n_way=10, k_shot=1, q_query=15):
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
        torch.tensor(query_y)
    )

def main():
    set_seed(CFG["seed"])
    device = CFG["device"]
    print("Preparing CUB dataset...")
    ds, class_to_indices = prepare_cub(image_size=CFG["image_size"])
    print(f"Total CUB classes: {len(class_to_indices)}")

    model = MetaMobileNet(num_classes=CFG["n_way"], pretrained=False)
    model.load_state_dict(torch.load(CFG["save_path"], map_location=device))
    model.to(device).eval()

    print("Evaluating on 10 random CUB classes (1-shot)...")
    episodes = 100
    accs = []
    for _ in tqdm(range(episodes)):
        sx, sy, qx, qy = sample_cub_task(ds, class_to_indices, n_way=CFG["n_way"],
                                         k_shot=CFG["k_shot"], q_query=CFG["q_query"])
        sx, sy, qx, qy = sx.to(device), sy.to(device), qx.to(device), qy.to(device)
        inner_opt = optim.SGD(model.parameters(), lr=CFG["inner_lr"])
        loss_fn = torch.nn.CrossEntropyLoss()
        with higher.innerloop_ctx(model, inner_opt, copy_initial_weights=True) as (fmodel, diffopt):
            for _ in range(CFG["inner_steps"]):
                s_logits = fmodel(sx)
                s_loss = loss_fn(s_logits, sy)
                diffopt.step(s_loss)
            q_logits = fmodel(qx)
            acc = accuracy(q_logits, qy)
            accs.append(acc)

    print(f"Meta-test on CUB (10-way 1-shot): mean acc = {np.mean(accs):.2f}%, std = {np.std(accs):.2f}%")

if __name__ == "__main__":
    main()
