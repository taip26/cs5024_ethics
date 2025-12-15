import torch
from torch.utils.data import Dataset, Sampler
import random
from PIL import Image
from io import BytesIO


class BalancedCombinedDataset(Dataset):
    """Dataset that ensures balanced sampling from each source dataset"""
    
    def __init__(self, datasets, dataset_names, transform=None, sampling_strategy='balanced'):
        """
        Args:
            datasets: list of HuggingFace datasets
            dataset_names: list of names for each dataset
            transform: optional transform to apply to images
            sampling_strategy: 'balanced' (equal samples from each) or 'proportional' (by size)
        """
        self.datasets = datasets
        self.dataset_names = dataset_names
        self.transform = transform
        self.sampling_strategy = sampling_strategy
        
        self.lengths = [len(ds) for ds in datasets]
        
        if sampling_strategy == 'balanced':
            # Each epoch sees equal samples from each dataset
            self.total_length = max(self.lengths) * len(datasets)
        else:
            # Proportional to dataset sizes
            self.total_length = sum(self.lengths)
        
        print(f"Balanced combined dataset created ({sampling_strategy}):")
        for name, length in zip(dataset_names, self.lengths):
            print(f"  {name}: {length:,} samples")
        print(f"  Effective size per epoch: {self.total_length:,}")
    
    def __len__(self):
        return self.total_length
    
    def _get_image(self, item):
        """Convert image to PIL Image regardless of format"""
        img = item['image']
        
        if isinstance(img, bytes):
            img = Image.open(BytesIO(img))
        elif isinstance(img, dict) and 'bytes' in img:
            img = Image.open(BytesIO(img['bytes']))
        elif not isinstance(img, Image.Image):
            try:
                img = Image.fromarray(img)
            except:
                pass
        
        # Convert to RGB to ensure 3 channels (handles RGBA, L, etc.)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        return img
    
    def __getitem__(self, idx):
        # Handle tuple indices from BalancedBatchSampler
        if isinstance(idx, tuple):
            dataset_idx, local_idx = idx
        elif self.sampling_strategy == 'balanced':
            # Round-robin through datasets, with wrapping for smaller datasets
            dataset_idx = idx % len(self.datasets)
            local_idx = (idx // len(self.datasets)) % self.lengths[dataset_idx]
        else:
            # Similar to CombinedDataset
            dataset_idx = 0
            remaining = idx
            for i, length in enumerate(self.lengths):
                if remaining < length:
                    dataset_idx = i
                    local_idx = remaining
                    break
                remaining -= length
        
        # Get item and process
        item = self.datasets[dataset_idx][local_idx]
        image = self._get_image(item)
        
        if self.transform:
            image = self.transform(image)
        
        label = item.get('label', 0)
        if isinstance(label, str):
            label = 1 if label.lower() in ['fake', '1', 'generated'] else 0
        
        return {
            'image': image,
            'label': label,
            'dataset_source': self.dataset_names[dataset_idx]
        }

class BalancedBatchSampler(Sampler):
    def __init__(self, datasets, batch_size):
        assert batch_size % len(datasets) == 0, "Batch size must divide number of datasets"
        self.datasets = datasets
        self.batch_size = batch_size
        self.samples_per_dataset = batch_size // len(datasets)
        self.lengths = [len(ds) for ds in datasets]

    def __iter__(self):
        iters = [iter(torch.randperm(l).tolist()) for l in self.lengths]

        while True:
            batch = []
            for i, ds in enumerate(self.datasets):
                for _ in range(self.samples_per_dataset):
                    try:
                        idx = next(iters[i])
                    except StopIteration:
                        iters[i] = iter(torch.randperm(self.lengths[i]).tolist())
                        idx = next(iters[i])

                    # Encode which dataset
                    batch.append((i, idx))

            random.shuffle(batch)
            yield batch

    def __len__(self):
        return min(self.lengths) * len(self.datasets) // self.batch_size