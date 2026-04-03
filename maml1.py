import torch
import torch.nn as nn
import torch.optim as optim
from utils import accuracy
from collections import OrderedDict

class MAMLTrainer:
    def __init__(self, model, cfg):
        self.model = model.to(cfg["device"])
        self.cfg = cfg
        self.device = cfg["device"]

        
        self.outer_opt = optim.Adam(
            self.model.parameters(),
            lr=cfg["meta_lr"],
            weight_decay=1e-4
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def forward_with_weights(self, model, x, fast_weights=None):
        """
        Forward pass with manually updated weights (used in inner loop).
        """
        if fast_weights is None:
            return model(x)

        # Manual forward with updated weights
        x = model.features(x)
        x = model.avgpool(x)
        x = torch.flatten(x, 1)
        w, b = fast_weights['classifier.weight'], fast_weights['classifier.bias']
        x = torch.nn.functional.linear(x, w, b)
        return x

    def adapt_and_eval_task(self, support_x, support_y, query_x, query_y):
        """
        Perform one differentiable inner-loop update, evaluate on query set.
        Uses first-order MAML for stability and includes parameter regularization.
        """
        support_x, support_y = support_x.to(self.device), support_y.to(self.device)
        query_x, query_y = query_x.to(self.device), query_y.to(self.device)

        # --- Inner Loop (support set adaptation) ---
        logits = self.model(support_x)
        loss = self.loss_fn(logits, support_y)

        grads = torch.autograd.grad(loss, self.model.parameters(), create_graph=False)

        fast_weights = OrderedDict()
        for (name, param), grad in zip(self.model.named_parameters(), grads):
            fast_weights[name] = param - self.cfg["inner_lr"] * grad

        # --- Outer Loop (query evaluation) ---
        q_logits = self.forward_with_weights(self.model, query_x, fast_weights)
        q_loss = self.loss_fn(q_logits, query_y)

        #  Weight-Difference Regularization (detached for stability)
        reg_param = 0.0
        for (name, param), fast_w in zip(self.model.named_parameters(), fast_weights.values()):
            reg_param += torch.norm(fast_w.detach() - param, 2)
        q_loss = q_loss + self.cfg.get("lambda_param_reg", 1e-4) * reg_param


        q_acc = accuracy(q_logits, query_y)
        return q_loss, q_acc

    def train(self, meta_loader, epochs=10, steps_per_epoch=100, save_path="maml_trained.pth"):
        """
        Meta-training loop
        """
        for epoch in range(epochs):
            meta_losses, meta_accs = [], []
            for step in range(steps_per_epoch):
                tasks = next(meta_loader)
                self.outer_opt.zero_grad()
                meta_loss, meta_acc = 0.0, 0.0

                for sx, sy, qx, qy in tasks:
                    q_loss, q_acc = self.adapt_and_eval_task(sx, sy, qx, qy)
                    meta_loss += q_loss
                    meta_acc += q_acc

                meta_loss /= len(tasks)
                meta_acc /= len(tasks)

                meta_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.outer_opt.step()

                meta_losses.append(meta_loss.item())
                meta_accs.append(meta_acc)

            avg_loss = sum(meta_losses) / len(meta_losses)
            avg_acc = sum(meta_accs) / len(meta_accs)
            print(f"Epoch {epoch+1}: Meta Loss={avg_loss:.4f}, Meta Acc={avg_acc:.2f}")

            torch.save(self.model.state_dict(), save_path)
            print(f" Model saved to {save_path}")
