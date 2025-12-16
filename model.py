import torch
import torch.nn as nn
from torchvision import models
from config import config


class PlantDiseaseModel:
    """植物病害分类模型"""

    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.model = None

    def create_model(self, model_name='resnet50', pretrained=True):
        """创建模型"""
        if model_name == 'resnet50':
            self.model = models.resnet50(pretrained=pretrained)
            # 修改最后一层
            num_ftrs = self.model.fc.in_features
            self.model.fc = nn.Linear(num_ftrs, self.num_classes)

        elif model_name == 'efficientnet':
            self.model = models.efficientnet_b0(pretrained=pretrained)
            num_ftrs = self.model.classifier[1].in_features
            self.model.classifier[1] = nn.Linear(num_ftrs, self.num_classes)

        elif model_name == 'mobilenet':
            self.model = models.mobilenet_v2(pretrained=pretrained)
            num_ftrs = self.model.classifier[1].in_features
            self.model.classifier[1] = nn.Linear(num_ftrs, self.num_classes)

        else:
            raise ValueError(f"不支持的模型: {model_name}")

        return self.model

    def setup_training(self, model):
        """设置训练参数"""
        # 损失函数
        criterion = nn.CrossEntropyLoss()

        # 优化器
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

        # 学习率调度器
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

        return criterion, optimizer, scheduler