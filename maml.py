# maml.py
import torch
import torch.nn as nn
import torch.optim as optim
import higher
from tqdm import tqdm
from utils import accuracy

class MAMLTrainer:
    def __init__(self, model, cfg):
        self.model = model
        self.cfg = cfg
        self.device = cfg["device"]
        self.outer_opt = optim.Adam(self.model.parameters(), lr=cfg["meta_lr"])
        self.loss_fn = nn.CrossEntropyLoss()

    def adapt_and_eval_task(self, support_x, support_y, query_x, query_y):
        inner_opt = optim.SGD(self.model.parameters(), lr=self.cfg["inner_lr"])
        support_x, support_y = support_x.to(self.device), support_y.to(self.device)
        query_x, query_y = query_x.to(self.device), query_y.to(self.device)
        with higher.innerloop_ctx(self.model, inner_opt, copy_initial_weights=True) as (fmodel, diffopt):
            for _ in range(self.cfg["inner_steps"]):
                s_logits = fmodel(support_x)
                s_loss = self.loss_fn(s_logits, support_y)
                diffopt.step(s_loss)
            q_logits = fmodel(query_x)
            q_loss = self.loss_fn(q_logits, query_y)
            q_acc = accuracy(q_logits, query_y)
        return q_loss, q_acc

    def train(self, meta_loader, epochs, steps_per_epoch, save_path):
        for epoch in range(epochs):
            pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch+1}/{epochs}")
            for _ in pbar:
                batch = next(meta_loader)
                self.outer_opt.zero_grad()
                meta_loss, meta_acc = 0, 0
                for sx, sy, qx, qy in batch:
                    q_loss, q_acc = self.adapt_and_eval_task(sx, sy, qx, qy)
                    meta_loss += q_loss
                    meta_acc += q_acc
                meta_loss /= len(batch)
                meta_acc /= len(batch)
                meta_loss.backward()
                self.outer_opt.step()
                pbar.set_postfix({"loss": f"{meta_loss.item():.4f}", "acc": f"{meta_acc:.2f}"})
            torch.save(self.model.state_dict(), save_path)
            print(f"Epoch {epoch+1} saved to {save_path}")
        print("Training complete.")
