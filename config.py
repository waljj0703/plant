import os
import  torch

class Config:
    """配置参数类"""

    def __init__(self):
        # 数据路径 - 请根据您的实际路径修改
        self.data_path = "PlantVillage"  # 修改为您的数据集路径

        # 训练参数
        self.batch_size = 32
        self.num_epochs = 25
        self.learning_rate = 0.001
        self.num_workers = 4

        # 图像参数
        self.img_size = 224

        # 模型保存路径
        self.model_save_path = "saved_models"
        self.best_model_name = "best_model.pth"

        # 设备配置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def discover_classes(self, data_path=None):
        """从文件夹结构自动发现类别"""
        if data_path is None:
            data_path = self.data_path

        classes = [d for d in os.listdir(data_path)
                   if os.path.isdir(os.path.join(data_path, d))]
        classes.sort()
        return classes


# 全局配置实例
config = Config()