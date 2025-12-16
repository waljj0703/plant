import torch
import os
from dataset import get_data_loaders
from model import PlantDiseaseModel
from train import Trainer
from utils import plot_training_history, plot_confusion_matrix
from config import config


def main():
    """主函数"""
    print("PlantVillage 植物病害分类项目")
    print("=" * 50)

    # 检查数据路径
    if not os.path.exists(config.data_path):
        print(f"错误: 数据路径不存在: {config.data_path}")
        print("请修改 config.py 中的 data_path 为您的实际路径")
        return

    # 获取数据加载器
    print("加载数据...")
    train_loader, val_loader, class_names = get_data_loaders()

    print(f"发现 {len(class_names)} 个类别:")
    for i, class_name in enumerate(class_names):
        print(f"  {i + 1:2d}. {class_name}")

    # 创建模型
    print("\n创建模型...")
    model_manager = PlantDiseaseModel(len(class_names))
    model = model_manager.create_model('resnet50', pretrained=True)
    model = model.to(config.device)

    # 设置训练
    criterion, optimizer, scheduler = model_manager.setup_training(model)

    # 创建训练器
    trainer = Trainer(model, criterion, optimizer, scheduler, config.device)

    # 开始训练
    print("\n开始训练...")
    trainer.train(train_loader, val_loader, config.num_epochs)

    # 绘制训练历史
    print("\n绘制训练历史...")
    plot_training_history(trainer, save_path='training_history.png')

    # 绘制混淆矩阵
    print("\n绘制混淆矩阵...")
    plot_confusion_matrix(model, val_loader, class_names, config.device,
                          save_path='confusion_matrix.png')

    print("\n训练完成！")


if __name__ == "__main__":
    # 在文件开头添加导入
    import torch
    import torch.nn as nn
    from torchvision import transforms, models

    main()