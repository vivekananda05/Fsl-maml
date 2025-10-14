import random
from collections import defaultdict
from PIL import Image
import numpy as np
import torch
from torchvision import transforms, datasets

class CIFAR100FewShot:
    def __init__(self, root="/mnt/DATA1/vivekananda/cifar_data", image_size=84, seed=42):
        """
        Loads CIFAR100 (train + test) then splits classes into train/val/test class splits.
        We'll keep images as PIL and apply transforms when sampling tasks.
        """
        self.seed = seed
        self.rng = random.Random(seed)

        ds_train = datasets.CIFAR100(root=root, train=True, download=True)
        ds_test = datasets.CIFAR100(root=root, train=False, download=True)

        all_data = np.concatenate([ds_train.data, ds_test.data], axis=0)
        all_targets = np.concatenate([np.array(ds_train.targets), np.array(ds_test.targets)], axis=0)

        # Build mapping: class_id -> list of PIL images (numpy -> PIL)
        self.class_to_images = defaultdict(list)
        for img_np, target in zip(all_data, all_targets):
            img = Image.fromarray(img_np)
            self.class_to_images[int(target)].append(img)

        # ensure deterministic class order then shuffle to create splits
        self.all_classes = list(sorted(self.class_to_images.keys()))
        self.rng.shuffle(self.all_classes)

        self.transform = transforms.Compose([
            transforms.RandAugment(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])

    def get_splits(self, n_train=80, n_val=10, n_test=10):
        assert n_train + n_val + n_test <= len(self.all_classes)
        train = self.all_classes[:n_train]
        val = self.all_classes[n_train:n_train+n_val]
        test = self.all_classes[n_train+n_val:n_train+n_val+n_test]
        return train, val, test

    def sample_task(self, class_subset, n_way=10, k_shot=1, q_query=10):
        """
        Sample one N-way K-shot task from provided class_subset (list of class ids).
        Returns support_x, support_y, query_x, query_y as tensors.
        """
        chosen = self.rng.sample(class_subset, k=n_way)
        support_images = []
        support_labels = []
        query_images = []
        query_labels = []
        for i, cls in enumerate(chosen):
            imgs = self.class_to_images[cls]
            # ensure enough images
            assert len(imgs) >= k_shot + q_query, f"class {cls} has insufficient images"
            sampled = self.rng.sample(imgs, k_shot + q_query)
            support = sampled[:k_shot]
            query = sampled[k_shot:]
            for im in support:
                support_images.append(self.transform(im))
                support_labels.append(i)  # relabel 0..n_way-1
            for im in query:
                query_images.append(self.transform(im))
                query_labels.append(i)

        support_x = torch.stack(support_images)   # [n_way * k_shot, C, H, W]
        support_y = torch.tensor(support_labels, dtype=torch.long)
        query_x = torch.stack(query_images)
        query_y = torch.tensor(query_labels, dtype=torch.long)
        return support_x, support_y, query_x, query_y


class MetaDataLoader:
    def __init__(self, fewshot_ds:CIFAR100FewShot, class_subset, meta_batch_size=16,
                 n_way=10, k_shot=1, q_query=10, seed=42):
        self.ds = fewshot_ds
        self.class_subset = class_subset
        self.meta_batch_size = meta_batch_size
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.rng = random.Random(seed)

    def __iter__(self):
        return self

    def __next__(self):
        tasks = []
        for _ in range(self.meta_batch_size):
            task = self.ds.sample_task(self.class_subset, n_way=self.n_way, k_shot=self.k_shot, q_query=self.q_query)
            tasks.append(task)
        # returns list of tuples [(sx, sy, qx, qy), ...]
        return tasks

