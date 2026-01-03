import sys
import os

import warnings

warnings.filterwarnings('ignore', category=UserWarning)
import matplotlib

try:
    matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    matplotlib.rcParams['axes.unicode_minus'] = False
except:
    pass

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt


def predict_single_image(img_path, model):
    """预测单张图片"""
    img = cv2.imread(img_path)
    if img is None:
        print(f"错误：无法读取图片 {img_path}")
        return None, None

    img = cv2.resize(img, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)[0][0]

    if prediction > 0.5:
        return "白内障", float(prediction)
    else:
        return "正常", float(1 - prediction)


def predict_new_image(img_path):
    """预测新图片"""
    try:
        model = keras.models.load_model('model/eye_model.keras')
        print(f"✓ 模型加载成功")
    except:
        try:
            model = keras.models.load_model('model/eye_model.h5')
            print(f"✓ 模型加载成功（旧格式）")
        except:
            print("错误：无法加载模型，请确保已训练模型")
            print("运行命令：python eye_classification.py")
            return None, None

    result, confidence = predict_single_image(img_path, model)

    if result:
        print("\n" + "=" * 50)
        print("✨ 白内障识别结果 ✨")
        print("=" * 50)
        print(f"📁 图片: {img_path}")
        print(f"🔍 预测结果: {result}")
        print(f"📊 置信度: {confidence:.2%}")
        print("=" * 50)

        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            plt.figure(figsize=(10, 8))
            plt.imshow(img)
            plt.title(f"白内障识别结果\n预测: {result} | 置信度: {confidence:.2%}", fontsize=16)
            plt.axis('off')

            if result == "白内障":
                plt.gca().spines['bottom'].set_color('red')
                plt.gca().spines['top'].set_color('red')
                plt.gca().spines['left'].set_color('red')
                plt.gca().spines['right'].set_color('red')
                plt.gca().spines['bottom'].set_linewidth(3)
                plt.gca().spines['top'].set_linewidth(3)
                plt.gca().spines['left'].set_linewidth(3)
                plt.gca().spines['right'].set_linewidth(3)
            else:
                plt.gca().spines['bottom'].set_color('green')
                plt.gca().spines['top'].set_color('green')
                plt.gca().spines['left'].set_color('green')
                plt.gca().spines['right'].set_color('green')
                plt.gca().spines['bottom'].set_linewidth(3)
                plt.gca().spines['top'].set_linewidth(3)
                plt.gca().spines['left'].set_linewidth(3)
                plt.gca().spines['right'].set_linewidth(3)

            plt.tight_layout()
            plt.show()
        else:
            print("⚠ 无法显示图片")

    return result, confidence


if __name__ == "__main__":
    print("=== 白内障识别系统 ===")

    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        if os.path.exists(img_path):
            predict_new_image(img_path)
        else:
            print(f"❌ 图片不存在: {img_path}")
    else:
        print("请选择要识别的眼球图片")
        print("-" * 30)

        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()

        img_path = filedialog.askopenfilename(
            title="选择眼球图片",
            filetypes=[
                ("图片文件", "*.jpg;*.jpeg;*.png;*.bmp"),
                ("所有文件", "*.*")
            ]
        )

        if img_path:
            predict_new_image(img_path)
        else:
            print("❌ 未选择图片")

    print("\n程序结束")