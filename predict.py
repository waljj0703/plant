import torch
from torchvision import transforms
from PIL import Image
import numpy as np
from model import PlantDiseaseModel
from config import config


class Predictor:
    """预测器类"""

    def __init__(self, model_path, class_names):
        self.class_names = class_names
        self.device = config.device

        # 加载模型
        self.model = self._load_model(model_path)

        # 图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((config.img_size, config.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _load_model(self, model_path):
        """加载训练好的模型"""
        model = PlantDiseaseModel(len(self.class_names))
        model = model.create_model('resnet50', pretrained=False)

        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()

        return model

    def predict(self, image_path):
        """预测单张图像"""
        # 加载图像
        image = Image.open(image_path).convert('RGB')

        # 预处理
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # 预测
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            predicted_class = torch.argmax(probabilities).item()
            confidence = probabilities[predicted_class].item()

        return {
            'class_name': self.class_names[predicted_class],
            'class_id': predicted_class,
            'confidence': confidence,
            'all_probabilities': {
                self.class_names[i]: prob.item()
                for i, prob in enumerate(probabilities)
            }
        }

    def predict_batch(self, image_paths):
        """批量预测"""
        results = []
        for image_path in image_paths:
            try:
                result = self.predict(image_path)
                result['image_path'] = image_path
                results.append(result)
            except Exception as e:
                print(f"处理图像 {image_path} 时出错: {e}")

        return results