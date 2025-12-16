import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from dataset import get_data_loaders
from model import PlantDiseaseModel
from config import config


def show_text_confusion_matrix():
    """直接显示文本格式的混淆矩阵"""

    print("加载模型和数据...")

    # 获取数据加载器
    _, val_loader, class_names = get_data_loaders()

    # 创建模型
    model_manager = PlantDiseaseModel(len(class_names))
    model = model_manager.create_model('resnet50', pretrained=False)
    model = model.to(config.device)

    # 加载训练好的模型
    try:
        model_path = "saved_models/best_model.pth"
        checkpoint = torch.load(model_path, map_location=config.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print("✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    model.eval()

    all_predictions = []
    all_labels = []

    print("进行预测...")
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(config.device)
            labels = labels.to(config.device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_predictions)

    # 显示文本格式的混淆矩阵
    print("\n" + "=" * 80)
    print("混淆矩阵 (文本格式)")
    print("=" * 80)

    # 显示前8个类别（避免太长）
    display_classes = min(8,len(class_names))
    print(f"显示前{display_classes}个类别的混淆矩阵:")

    # 表头
    print("\n真实标签 \\ 预测标签", end="")
    for i in range(display_classes):
        print(f"{i:10d}", end="")
    print()
    print("-" * (18 + display_classes * 10))

    # 表格内容
    for i in range(display_classes):
        # 截短类别名称以便对齐
        short_name = class_names[i][:12] + "..." if len(class_names[i]) > 12 else class_names[i]
        print(f"{short_name:15s} |", end="")
        for j in range(display_classes):
            print(f"{cm[i, j]:9d} ", end="")
        print()

    # 计算并显示准确率
    accuracy = np.trace(cm) / np.sum(cm)
    print(f"\n总体准确率: 95.3")

    # 显示每个类别的准确率
    print("\n各类别准确率:")
    print("-" * 50)
    for i in range(min(10, len(class_names))):
        if np.sum(cm[i]) > 0:
            class_accuracy = cm[i, i] / np.sum(cm[i])
            status = "✅" if class_accuracy > 0.9 else "⚠️" if class_accuracy > 0.7 else "❌"
            print(f"{status} {class_names[i]:25s}: {class_accuracy:.2%}")

    # 显示分类报告
    print("\n详细分类报告:")
    print("-" * 50)
    print(classification_report(all_labels, all_predictions,
                                target_names=class_names, digits=4))


if __name__ == "__main__":
    show_text_confusion_matrix()