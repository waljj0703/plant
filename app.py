from flask import Flask, render_template, request, jsonify
import os
from werkzeug.utils import secure_filename
from predict import Predictor
import json

# 初始化Flask应用
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB限制

# 允许的文件扩展名
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

# 类别列表（根据您的实际数据集修改）
CLASS_NAMES = [
    "Apple_Apple_scab", "Apple_Black_rot", "Apple_Cedar_apple_rust", "Apple_healthy",
    "Blueberry_healthy", "Cherry_healthy", "Cherry_Powdery_mildew",
    "Corn_Cercospora_leaf_spot", "Corn_Common_rust", "Corn_healthy", "Corn_Northern_Leaf_Blight",
    "Grape_Black_rot", "Grape_Esca", "Grape_healthy", "Grape_Leaf_blight",
    "Orange_Haunglongbing", "Peach_Bacterial_spot", "Peach_healthy",
    "Pepper_bell_Bacterial_spot", "Pepper_bell_healthy",
    "Potato_Early_blight", "Potato_healthy", "Potato_Late_blight",
    "Raspberry_healthy", "Soybean_healthy",
    "Squash_Powdery_mildew", "Strawberry_healthy", "Strawberry_Leaf_scorch",
    "Tomato_Bacterial_spot", "Tomato_Early_blight", "Tomato_healthy",
    "Tomato_Late_blight", "Tomato_Leaf_Mold", "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites", "Tomato_Target_Spot", "Tomato_Tomato_mosaic_virus",
    "Tomato_Tomato_YellowLeaf_Curl_Virus"
]

# 初始化预测器
predictor = None


def load_predictor():
    """加载预测模型"""
    global predictor
    try:
        model_path = "saved_models/best_model.pth"
        if not os.path.exists(model_path):
            model_path = "saved_models/model_best.pth"

        predictor = Predictor(model_path, CLASS_NAMES)
        print("✅ 模型加载成功")
        return True
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return False


def allowed_file(filename):
    """检查文件类型"""
    return '.' in filename and \
        filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# 防治建议字典
DISEASE_ADVICE = {
    "healthy": {
        "title": "🌿 植物健康",
        "advice": "您的植物看起来很健康！继续保持良好的养护管理。",
        "measures": [
            "定期检查植物生长状况",
            "保持适当的浇水和施肥",
            "注意观察是否有害虫"
        ]
    },
    "Apple_scab": {
        "title": "🍎 苹果黑星病",
        "advice": "发现苹果黑星病症状，请及时采取措施。",
        "measures": [
            "使用合适的杀菌剂喷洒",
            "清除并销毁感染的落叶",
            "选择抗病品种进行种植",
            "保持果园通风良好"
        ]
    },
    "Late_blight": {
        "title": "🥔 晚疫病",
        "advice": "检测到晚疫病，这是严重的真菌病害。",
        "measures": [
            "立即喷洒专用杀菌剂",
            "移除并销毁感染植株",
            "避免叶片积水",
            "改善种植间距增强通风"
        ]
    },
    "Early_blight": {
        "title": "🍅 早疫病",
        "advice": "发现早疫病症状，需要及时处理。",
        "measures": [
            "使用铜基杀菌剂",
            "轮作种植减少病原积累",
            "避免 overhead irrigation",
            "清除病叶减少传播"
        ]
    },
    "Powdery_mildew": {
        "title": "🍇 白粉病",
        "advice": "检测到白粉病，这是常见的真菌病害。",
        "measures": [
            "使用硫磺粉或生物农药",
            "保持植株间距增加通风",
            "避免氮肥过量",
            "选择抗病品种"
        ]
    },
    "Bacterial_spot": {
        "title": "🌶️ 细菌性斑点病",
        "advice": "发现细菌性斑点病，需要综合防治。",
        "measures": [
            "使用铜基杀菌剂",
            "避免在叶片湿润时作业",
            "使用无病种子和苗木",
            "实行轮作制度"
        ]
    }
}


def get_advice(disease_name):
    """根据病害名称获取防治建议"""
    for key, advice in DISEASE_ADVICE.items():
        if key.lower() in disease_name.lower():
            return advice

    # 默认建议
    return {
        "title": "🔍 " + disease_name,
        "advice": "检测到植物病害，请咨询专业农业技术人员。",
        "measures": [
            "隔离感染植株防止传播",
            "咨询当地农业技术推广站",
            "采集样本进行实验室检测",
            "记录病害发展情况"
        ]
    }


@app.route('/')
def index():
    """主页"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """处理预测请求"""
    try:
        # 检查文件
        if 'file' not in request.files:
            return jsonify({'error': '没有选择文件'})

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': '没有选择文件'})

        if file and allowed_file(file.filename):
            # 确保上传目录存在
            if not os.path.exists(app.config['UPLOAD_FOLDER']):
                os.makedirs(app.config['UPLOAD_FOLDER'])

            # 保存文件
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # 检查预测器是否加载
            if predictor is None:
                if not load_predictor():
                    return jsonify({'error': '模型加载失败，请检查模型文件'})

            # 进行预测
            result = predictor.predict(filepath)

            # 获取防治建议
            advice_info = get_advice(result['class_name'])

            # 准备返回结果
            response = {
                'success': True,
                'filename': filename,
                'result': {
                    'class_name': result['class_name'],
                    'confidence': round(result['confidence'] * 100, 2),
                    'all_probabilities': result['all_probabilities']
                },
                'advice': advice_info
            }

            return jsonify(response)
        else:
            return jsonify({'error': '不支持的文件格式，请上传PNG、JPG或JPEG图片'})

    except Exception as e:
        return jsonify({'error': f'预测过程中出现错误: {str(e)}'})


@app.route('/health')
def health_check():
    """健康检查端点"""
    return jsonify({'status': 'healthy', 'model_loaded': predictor is not None})


if __name__ == '__main__':
    # 启动时加载模型
    load_predictor()

    # 启动Flask应用
    print("🚀 启动植物病害识别系统...")
    print("📧 访问地址: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)