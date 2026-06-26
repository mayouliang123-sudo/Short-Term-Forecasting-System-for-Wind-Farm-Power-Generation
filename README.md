# 🌬️ 风电场发电功率短期预测系统

基于 **CNN-LSTM 深度学习模型** 的风电场发电功率短期预测系统。

---

## 📋 项目简介

利用 CNN 提取局部特征 + LSTM 捕获时序依赖，融合风速、风向、温度、湿度、阵风风速等多维气象数据，实现风电场未来发电功率的精准预测。

- **数据来源：** Kaggle [Wind Power Generation Data - Forecasting](https://www.kaggle.com/datasets/mubashirrahim/wind-power-generation-data-forecasting)（4个真实风电场SCADA数据）
- **模型架构：** Conv1D × 2 → MaxPooling × 2 → LSTM(128) → LSTM(64) → Dense(32) → Dense(4)
- **预测步长：** 1小时 / 2小时 / 4小时 / 16小时
- **技术栈：** Python 3.11 + TensorFlow + Streamlit

---

## 🚀 一键运行

### 方法一：双击启动（推荐）

```
双击 run.bat
```

程序会自动检测 Python 环境、安装依赖、启动系统。

### 方法二：命令行启动

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载数据集（首次运行）
python download_dataset.py

# 3. 启动系统
streamlit run app.py
```

启动后在浏览器访问 **http://localhost:8501**

---

## 📁 目录结构

```
发电功率预测/
├─ data/
│  ├─ raw/              # Kaggle 原始数据集（CSV）
│  └─ processed/        # 清洗后的数据
├─ models/
│  └─ saved/            # 训练好的模型权重（.h5）
├─ app.py               # Streamlit 主程序（5页面）
├─ data_utils.py        # 数据加载 + 预处理工具
├─ model.py             # CNN-LSTM 模型定义 + 训练 + 保存/加载
├─ download_dataset.py  # Kaggle 数据集下载脚本
├─ launcher.py          # Python 环境检测 + 自动安装 + 启动
├─ requirements.txt     # 依赖清单（精确版本号）
├─ run.bat              # Windows 一键启动脚本
└─ README.md            # 本文件
```

---

## 🔧 环境要求

| 组件 | 版本要求 |
|------|----------|
| Python | 3.9 ~ 3.11 |
| TensorFlow | 2.13.0 |
| Streamlit | 1.28.2 |
| 操作系统 | Windows 10/11 |

---

## 📊 功能模块

| 模块 | 功能 |
|------|------|
| 🏠 系统首页 | 项目介绍、技术路线、架构展示 |
| 📊 数据管理 | 加载真实风电场数据、数据清洗、异常值检测 |
| 🧠 模型训练 | CNN-LSTM 参数配置、训练监控、模型自动保存 |
| 📈 在线预测 | 输入实时气象参数、多步长功率预测、预警评估 |
| 📉 结果可视化 | 预测vs实际对比、误差分布、综合评估报告 |

---

## 📝 技术说明

### 输入特征（5维）
- 100m风速 (m/s)
- 100m风向 (度)
- 2m温度 (℃)
- 相对湿度 (%)
- 阵风风速 (m/s)

### 输出（4维）
归一化发电功率（0~1），表示占最大容量的百分比，对应 1小时/2小时/4小时/16小时 预测。

### 评价指标
- **MAE** — 平均绝对误差
- **RMSE** — 均方根误差
- **MAPE** — 平均绝对百分比误差
- **R²** — 决定系数

---

## ⚠️ 注意事项

1. 首次运行需执行 `python download_dataset.py` 下载 Kaggle 数据集（约 10MB）
2. TensorFlow 安装较大（~500MB），首次依赖安装可能需要 5-15 分钟
3. 模型训练完成后会自动保存到 `models/saved/`，下次可直接加载使用
