import torch
from config import CFG
from utils import set_seed, plot_training_curves
from datasets import CIFAR100FewShot, MetaDataLoader
from model import MetaMobileNet
from maml import MAMLTrainer
from tqdm import tqdm

#@torch.no_grad()
def evaluate_meta(model, cfg, meta_loader, steps=50):
    """Evaluate model meta-performance on validation tasks."""
    model = model.to(cfg["device"]) 
    model.eval()
    losses, accs = [], []
    trainer = MAMLTrainer(model, cfg)
    for _ in range(steps):
        batch = next(meta_loader)
        meta_loss, meta_acc = 0.0, 0.0
        for sx, sy, qx, qy in batch:
            q_loss, q_acc = trainer.adapt_and_eval_task(sx, sy, qx, qy)
            meta_loss += q_loss.item()
            meta_acc += q_acc
        losses.append(meta_loss / len(batch))
        accs.append(meta_acc / len(batch))
    return sum(losses)/len(losses), sum(accs)/len(accs)


def main():
    cfg = CFG
    set_seed(cfg["seed"])
    device = cfg["device"]

    print("Preparing CIFAR100 dataset with splits...")
    ds = CIFAR100FewShot(image_size=cfg["image_size"], seed=cfg["seed"])
    train_classes, val_classes, test_classes = ds.get_splits(
        n_train=cfg["train_classes"],
        n_val=cfg["val_classes"],
        n_test=cfg["test_classes"]
    )

    print(f"Train={len(train_classes)} classes, Val={len(val_classes)} classes, Test={len(test_classes)} classes")

    # Meta loaders
    train_loader = MetaDataLoader(ds, class_subset=train_classes,
                                  meta_batch_size=cfg["meta_batch_size"],
                                  n_way=cfg["n_way"], k_shot=cfg["k_shot"],
                                  q_query=cfg["q_query"], seed=cfg["seed"])
    val_loader = MetaDataLoader(ds, class_subset=val_classes,
                                meta_batch_size=cfg["meta_batch_size"],
                                n_way=cfg["n_way"], k_shot=cfg["k_shot"],
                                q_query=cfg["q_query"], seed=cfg["seed"])

    model = MetaMobileNet(num_classes=cfg["n_way"], pretrained=True).to(cfg["device"])
    trainer = MAMLTrainer(model, cfg)
    print("Starting MAML meta-training...")

    # To store curves
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(cfg["epochs"]):
        print(f"\n Epoch {epoch+1}/{cfg['epochs']}")
        model.train()
        epoch_losses, epoch_accs = [], []

        # Meta-train phase
        pbar = tqdm(range(200), desc="Meta-train steps")
        for _ in pbar:
            batch = next(train_loader)
            trainer.outer_opt.zero_grad()
            meta_loss, meta_acc = 0.0, 0.0
            for sx, sy, qx, qy in batch:
                q_loss, q_acc = trainer.adapt_and_eval_task(sx, sy, qx, qy)
                meta_loss += q_loss
                meta_acc += q_acc
            meta_loss /= len(batch)
            meta_acc /= len(batch)
            meta_loss.backward()
            trainer.outer_opt.step()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            epoch_losses.append(meta_loss.item())
            epoch_accs.append(meta_acc)
            pbar.set_postfix({"loss": f"{meta_loss.item():.4f}", "acc": f"{meta_acc:.2f}"})

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Validation phase
        val_loss, val_acc = evaluate_meta(model, cfg, val_loader, steps=50)

        # Logging
        avg_train_loss = sum(epoch_losses)/len(epoch_losses)
        avg_train_acc = sum(epoch_accs)/len(epoch_accs)
        train_losses.append(avg_train_loss)
        train_accs.append(avg_train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f" Epoch {epoch+1}: TrainLoss={avg_train_loss:.4f}, TrainAcc={avg_train_acc:.2f}, "
              f"ValLoss={val_loss:.4f}, ValAcc={val_acc:.2f}")

        # Save model if best val acc
        if val_acc >= max(val_accs):
            torch.save(model.state_dict(), cfg["save_path"])
            print(f" Model saved (best val acc {val_acc:.2f}%)")

    # Plot curves
    plot_training_curves(train_losses, val_losses, train_accs, val_accs,
                         save_path="/mnt/DATA1/vivekananda/fsl_output/maml_training_curves_7.png")

if __name__ == "__main__":
    main()
