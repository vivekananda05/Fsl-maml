# datasets.py
import random
import numpy as np
import torch
from collections import defaultdict
from PIL import Image
from torchvision import transforms, datasets

class CIFAR100FewShot:
    def __init__(self, root="/mnt/DATA1/vivekananda/fsl_project/cifar_data", image_size=224, seed=42):
        self.seed = seed
        self.rng = random.Random(seed)
        ds_train = datasets.CIFAR100(root=root, train=True, download=True)
        #ds_test = datasets.CIFAR100(root=root, train=False, download=True)

        #all_data = np.concatenate([ds_train.data, ds_test.data], axis=0)
        #all_targets = np.concatenate([ds_train.targets, ds_test.targets], axis=0)

        self.class_to_images = defaultdict(list)
        for img_np, target in zip(ds_train, ds_train.targets):
            img = Image.fromarray(img_np)
            self.class_to_images[int(target)].append(img)

        self.classes = list(self.class_to_images.keys())
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406],
                                 std=[0.229,0.224,0.225]),
        ])

    def sample_task(self, n_way=5, k_shot=1, q_query=15):
        chosen_classes = self.rng.sample(self.classes, n_way)
        support_imgs, support_labels, query_imgs, query_labels = [], [], [], []
        for i, cls in enumerate(chosen_classes):
            imgs = self.class_to_images[cls]
            sampled = self.rng.sample(imgs, k_shot + q_query)
            support = sampled[:k_shot]
            query = sampled[k_shot:]
            support_imgs += [self.transform(im) for im in support]
            query_imgs += [self.transform(im) for im in query]
            support_labels += [i]*k_shot
            query_labels += [i]*q_query
        return (
            torch.stack(support_imgs),
            torch.tensor(support_labels),
            torch.stack(query_imgs),
            torch.tensor(query_labels)
        )


class MetaDataLoader:
    """Simple infinite generator that yields batches of few-shot tasks"""
    def __init__(self, dataset, meta_batch_size=4, n_way=5, k_shot=1, q_query=15, seed=42):
        self.dataset = dataset
        self.meta_batch_size = meta_batch_size
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.rng = random.Random(seed)

    def __iter__(self):
        return self

    def __next__(self):
        batch = []
        for _ in range(self.meta_batch_size):
            batch.append(self.dataset.sample_task(self.n_way, self.k_shot, self.q_query))
        return batch
