// 全局变量
let currentFile = null;

// DOM元素
const fileInput = document.getElementById('fileInput');
const uploadBox = document.getElementById('uploadBox');
const imagePreview = document.getElementById('imagePreview');
const previewImage = document.getElementById('previewImage');
const actionSection = document.getElementById('actionSection');
const loading = document.getElementById('loading');
const resultSection = document.getElementById('resultSection');
const errorMessage = document.getElementById('errorMessage');

// 文件选择事件
fileInput.addEventListener('change', handleFileSelect);
uploadBox.addEventListener('dragover', handleDragOver);
uploadBox.addEventListener('drop', handleFileDrop);

function handleFileSelect(event) {
    const file = event.target.files[0];
    if (file) {
        processFile(file);
    }
}

function handleDragOver(event) {
    event.preventDefault();
    uploadBox.style.borderColor = '#764ba2';
    uploadBox.style.background = '#f0f2ff';
}

function handleFileDrop(event) {
    event.preventDefault();
    const file = event.dataTransfer.files[0];
    if (file) {
        processFile(file);
    }
    uploadBox.style.borderColor = '#667eea';
    uploadBox.style.background = '#f8f9ff';
}

function processFile(file) {
    // 检查文件类型
    if (!file.type.match('image.*')) {
        showError('请选择图片文件（PNG、JPG、JPEG）');
        return;
    }

    // 检查文件大小（16MB）
    if (file.size > 16 * 1024 * 1024) {
        showError('文件太大，请选择小于16MB的图片');
        return;
    }

    currentFile = file;

    // 显示图片预览
    const reader = new FileReader();
    reader.onload = function(e) {
        previewImage.src = e.target.result;
        imagePreview.style.display = 'block';
        uploadBox.style.display = 'none';
        actionSection.style.display = 'block';
        hideError();
        hideResults();
    };
    reader.readAsDataURL(file);
}

function clearImage() {
    currentFile = null;
    fileInput.value = '';
    imagePreview.style.display = 'none';
    uploadBox.style.display = 'block';
    actionSection.style.display = 'none';
    hideResults();
}

async function predictImage() {
    if (!currentFile) {
        showError('请先选择图片');
        return;
    }

    // 显示加载状态
    loading.style.display = 'block';
    actionSection.style.display = 'none';
    hideError();
    hideResults();

    try {
        const formData = new FormData();
        formData.append('file', currentFile);

        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            displayResults(data);
        } else {
            showError(data.error || '预测失败，请重试');
        }
    } catch (error) {
        showError('网络错误，请检查连接后重试');
    } finally {
        loading.style.display = 'none';
        actionSection.style.display = 'block';
    }
}

function displayResults(data) {
    const result = data.result;
    const advice = data.advice;

    // 显示诊断结果
    const diseaseNameElement = document.getElementById('diseaseName');
    diseaseNameElement.textContent = result.class_name;

    // 根据是否健康设置颜色
    if (result.class_name.toLowerCase().includes('healthy')) {
        diseaseNameElement.className = 'disease-name healthy';
    } else {
        diseaseNameElement.className = 'disease-name disease';
    }

    // 显示置信度
    document.getElementById('confidenceValue').textContent = result.confidence + '%';
    document.getElementById('confidenceFill').style.width = result.confidence + '%';

    // 显示防治建议
    document.getElementById('adviceTitle').textContent = advice.title;
    document.getElementById('adviceText').textContent = advice.advice;

    const measuresList = document.getElementById('adviceMeasures');
    measuresList.innerHTML = '';
    advice.measures.forEach(measure => {
        const li = document.createElement('li');
        li.textContent = measure;
        measuresList.appendChild(li);
    });

    // 显示详细概率分析
    displayProbabilities(result.all_probabilities);

    // 显示结果区域
    resultSection.style.display = 'block';
}

function displayProbabilities(probabilities) {
    const container = document.getElementById('probabilitiesList');
    container.innerHTML = '';

    // 转换为数组并排序
    const probArray = Object.entries(probabilities)
        .map(([name, prob]) => ({
            name: name,
            probability: prob * 100
        }))
        .sort((a, b) => b.probability - a.probability)
        .slice(0, 10); // 只显示前10个

    probArray.forEach(item => {
        const probItem = document.createElement('div');
        probItem.className = 'prob-item';

        probItem.innerHTML = `
            <div class="prob-name">${item.name}</div>
            <div class="prob-bar">
                <div class="prob-fill" style="width: ${item.probability}%"></div>
            </div>
            <div class="prob-value">${item.probability.toFixed(2)}%</div>
        `;

        container.appendChild(probItem);
    });
}

function showError(message) {
    errorMessage.textContent = message;
    errorMessage.style.display = 'block';
}

function hideError() {
    errorMessage.style.display = 'none';
}

function hideResults() {
    resultSection.style.display = 'none';
}

// 初始化
document.addEventListener('DOMContentLoaded', function() {
    console.log('植物病害识别系统已加载');
});