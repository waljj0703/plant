import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from config import config


class PlantVillageDataset(Dataset):
    """PlantVillage数据集类"""

    def __init__(self, data_path, transform=None, mode='train'):
        """
        参数:
            data_path: 数据集根路径
            transform: 图像变换
            mode: 'train', 'val', 或 'test'
        """
        self.data_path = data_path
        self.transform = transform
        self.mode = mode
        self.images = []
        self.labels = []

        # 发现类别
        self.classes = config.discover_classes(data_path)
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.idx_to_class = {idx: cls_name for cls_name, idx in self.class_to_idx.items()}

        # 收集图像路径和标签
        self._load_data()

    def _load_data(self):
        """加载数据路径和标签"""
        for class_name in self.classes:
            class_path = os.path.join(self.data_path, class_name)
            image_files = [f for f in os.listdir(class_path)
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

            # 简单的训练/验证分割 (80%训练, 20%验证)
            split_idx = int(0.8 * len(image_files))

            if self.mode == 'train':
                selected_files = image_files[:split_idx]
            else:  # val 或 test
                selected_files = image_files[split_idx:]

            for img_file in selected_files:
                self.images.append(os.path.join(class_path, img_file))
                self.labels.append(self.class_to_idx[class_name])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        # 加载图像
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label


def get_data_transforms():
    """获取数据预处理变换"""
    train_transform = transforms.Compose([
        transforms.Resize((config.img_size, config.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((config.img_size, config.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform


def get_data_loaders():
    """获取数据加载器"""
    train_transform, val_transform = get_data_transforms()

    # 创建数据集
    train_dataset = PlantVillageDataset(config.data_path, transform=train_transform, mode='train')
    val_dataset = PlantVillageDataset(config.data_path, transform=val_transform, mode='val')

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers
    )

    return train_loader, val_loader, train_dataset.classes