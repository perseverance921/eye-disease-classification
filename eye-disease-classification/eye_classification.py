import os
import warnings

warnings.filterwarnings('ignore', category=UserWarning)

import matplotlib
import matplotlib.font_manager as fm

try:
    font_names = ['Microsoft YaHei', 'SimHei', 'KaiTi', 'FangSong', 'Arial Unicode MS', 'DejaVu Sans']

    available_fonts = [f.name for f in fm.fontManager.ttflist]
    print("系统中可用的字体（部分）：")
    for font in available_fonts[:10]:
        print(f"  - {font}")

    selected_font = None
    for font_name in font_names:
        if any(font_name.lower() in f.lower() for f in available_fonts):
            selected_font = font_name
            break

    if selected_font:
        matplotlib.rcParams['font.sans-serif'] = [selected_font]
        print(f"✓ 使用字体: {selected_font}")
    else:
        print("⚠ 未找到中文字体，使用默认字体")
        matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']

    matplotlib.rcParams['axes.unicode_minus'] = False
except Exception as e:
    print(f"字体设置错误: {e}")

import numpy as np
import matplotlib.pyplot as plt
import cv2
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

normal_dir = "dataset/normal"
cataract_dir = "dataset/cataract"
model_save_path = "model/eye_model.keras"


def load_images(image_dir, label, img_size=(128, 128)):
    """
    加载图片并预处理

    参数:
    image_dir: 图片文件夹路径
    label: 图片标签（0=正常，1=白内障）
    img_size: 图片调整大小

    返回:
    图片数组和标签数组
    """
    images = []
    labels = []

    print(f"正在加载 {image_dir} 中的图片...")

    for filename in os.listdir(image_dir):
        if filename.endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            img_path = os.path.join(image_dir, filename)

            try:
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, img_size)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = img / 255.0
                    images.append(img)
                    labels.append(label)
            except Exception as e:
                print(f"加载图片 {filename} 时出错: {e}")

    print(f"成功加载 {len(images)} 张图片")
    return np.array(images), np.array(labels)


print("=== 开始加载数据 ===")
normal_images, normal_labels = load_images(normal_dir, label=0)
cataract_images, cataract_labels = load_images(cataract_dir, label=1)

X = np.concatenate([normal_images, cataract_images], axis=0)
y = np.concatenate([normal_labels, cataract_labels], axis=0)

print(f"\n总数据统计:")
print(f"正常眼球图片: {len(normal_images)} 张")
print(f"白内障眼球图片: {len(cataract_images)} 张")
print(f"总图片数量: {len(X)} 张")
print(f"图片形状: {X[0].shape}")

indices = np.arange(len(X))
np.random.shuffle(indices)
X = X[indices]
y = y[indices]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\n数据划分:")
print(f"训练集: {len(X_train)} 张图片")
print(f"测试集: {len(X_test)} 张图片")


def create_model(input_shape=(128, 128, 3)):
    """
    创建卷积神经网络模型

    返回:
    编译好的模型
    """
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),

        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),  # 防止过拟合

        layers.Dense(1, activation='sigmoid')
    ])

    return model


print("\n=== 创建模型 ===")
model = create_model()
model.summary()

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
print(f"\n类别权重: {class_weight_dict}")

print("\n=== 开始训练 ===")
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_split=0.2,
    class_weight=class_weight_dict,
    verbose=1
)

print("\n=== 模型评估 ===")
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"测试集准确率: {test_accuracy:.4f}")

y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print("\n=== 详细评估指标 ===")
print(f"准确率 (Accuracy): {accuracy:.4f}")
print(f"精确率 (Precision): {precision:.4f}")
print(f"召回率 (Recall): {recall:.4f}")
print(f"F1分数: {f1:.4f}")
print("\n混淆矩阵:")
print(conf_matrix)
print("(行: 真实标签, 列: 预测标签)")
print("[[正常预测正确, 白内障误判为正常]")
print(" [正常误判为白内障, 白内障预测正确]]")

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='训练准确率')
plt.plot(history.history['val_accuracy'], label='验证准确率')
plt.title('模型准确率')
plt.xlabel('训练轮数')
plt.ylabel('准确率')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='训练损失')
plt.plot(history.history['val_loss'], label='验证损失')
plt.title('模型损失')
plt.xlabel('训练轮数')
plt.ylabel('损失')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('model/training_history.png')
print("\n训练历史图表已保存为 'model/training_history.png'")

os.makedirs("model", exist_ok=True)
model.save(model_save_path)
print(f"\n模型已保存到: {model_save_path}")


def predict_single_image(img_path, model):
    """
    预测单张图片

    参数:
    img_path: 图片路径
    model: 训练好的模型

    返回:
    预测结果和概率
    """
    img = cv2.imread(img_path)
    img = cv2.resize(img, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)[0][0]

    if prediction > 0.5:
        return "白内障", prediction
    else:
        return "正常", 1 - prediction


print("\n=== 单张图片测试 ===")
print("注意：要测试单张图片，请修改下面的图片路径")

print("\n=== 随机展示8个测试样本的预测结果 ===")
plt.figure(figsize=(12, 10))
indices = np.random.choice(len(X_test), 8, replace=False)

for i, idx in enumerate(indices):
    plt.subplot(3, 4, i + 1)

    img = X_test[idx]
    true_label = "白内障" if y_test[idx] == 1 else "正常"

    pred_prob = model.predict(np.expand_dims(img, axis=0), verbose=0)[0][0]
    pred_label = "白内障" if pred_prob > 0.5 else "正常"
    confidence = pred_prob if pred_label == "白内障" else 1 - pred_prob

    plt.imshow(img)
    plt.title(f"真实: {true_label}\n预测: {pred_label}\n置信度: {confidence:.2f}")
    plt.axis('off')

    if (true_label == "白内障" and pred_label != "白内障") or \
            (true_label == "正常" and pred_label != "正常"):
        plt.gca().spines['bottom'].set_color('red')
        plt.gca().spines['top'].set_color('red')
        plt.gca().spines['left'].set_color('red')
        plt.gca().spines['right'].set_color('red')
        plt.gca().spines['bottom'].set_linewidth(3)
        plt.gca().spines['top'].set_linewidth(3)
        plt.gca().spines['left'].set_linewidth(3)
        plt.gca().spines['right'].set_linewidth(3)

plt.tight_layout()
plt.savefig('model/sample_predictions.png')
print("样本预测结果已保存为 'model/sample_predictions.png'")
plt.show()

print("\n=== 程序完成 ===")
print("你可以使用以下代码来预测新图片：")
print('''
def predict_new_image(img_path):
    """预测新图片"""
    model = keras.models.load_model('model/eye_model.keras')
    result, confidence = predict_single_image(img_path, model)
    print(f"预测结果: {result}")
    print(f"置信度: {confidence:.2%}")
    return result, confidence
''')