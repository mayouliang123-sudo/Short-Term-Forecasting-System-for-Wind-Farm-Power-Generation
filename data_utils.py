# -*- coding: utf-8 -*-
"""
数据预处理工具 — 真实数据加载、缺失值填充、异常值检测、归一化、序列构建

数据来源：Kaggle Wind Power Generation Data - Forecasting
四个风电场真实SCADA数据（2017年起，每小时一条）
"""
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler, StandardScaler


# ============================================================
#  特征列定义（基于Kaggle真实数据集）
#  将英文列名映射为中文，方便 Streamlit 界面展示
# ============================================================
# 用于模型训练的特征列（选择与风电功率最相关的5个特征）
FEATURE_COLS_EN = [
    'windspeed_100m',       # 100m轮毂高度风速
    'winddirection_100m',   # 100m风向
    'temperature_2m',       # 2m温度
    'relativehumidity_2m',  # 相对湿度
    'windgusts_10m',        # 阵风风速（替代气压，真实数据无气压列）
]

# 中文特征名（用于界面显示和DataFrame列名）
FEATURE_NAMES_CN = ['风速_100m (m/s)', '风向_100m (度)', '温度 (℃)', '湿度 (%)', '阵风风速 (m/s)']

# 原始英文列 → 中文名（必须与 FEATURE_NAMES_CN 中的列名一致）
COLUMN_MAP = {
    'Time': '时间',
    'windspeed_100m': '风速_100m (m/s)',
    'winddirection_100m': '风向_100m (度)',
    'temperature_2m': '温度 (℃)',
    'relativehumidity_2m': '湿度 (%)',
    'windgusts_10m': '阵风风速 (m/s)',
    'Power': '发电功率',
}

# 目标列
TARGET_COL_EN = 'Power'
TARGET_COL_CN = '发电功率'


def load_real_data(location=1):
    """
    从 data/raw/ 加载真实风电场数据

    参数:
        location: 风电场编号 (1-4)

    返回:
        DataFrame with Chinese column names，包含时间、5个气象特征、发电功率
    """
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'raw')
    filename = f'Location{location}.csv'
    filepath = os.path.join(data_dir, filename)

    if not os.path.isfile(filepath):
        raise FileNotFoundError(
            f"未找到数据文件: {filepath}\n"
            f"请先运行 download_dataset.py 下载Kaggle数据集"
        )

    # 读取原始CSV
    df = pd.read_csv(filepath)

    # 解析时间列
    df['Time'] = pd.to_datetime(df['Time'])

    # 重命名列为中文（方便Streamlit界面展示）
    df_renamed = df.rename(columns=COLUMN_MAP)

    # 选择需要的列：时间 + 5特征 + 目标
    cols_to_keep = ['时间'] + FEATURE_NAMES_CN + ['发电功率']
    df_out = df_renamed[cols_to_keep].copy()

    # 发电功率从0-1归一化值转换为百分比形式（保留0-1范围，模型更容易学习）
    # 不做转换，保持原始0-1归一化值

    print(f"[数据加载] Location{location}: {len(df_out)} 条记录")
    print(f"[数据加载] 时间范围: {df_out['时间'].min()} ~ {df_out['时间'].max()}")
    print(f"[数据加载] 缺失值统计: {df_out.isnull().sum().sum()}")

    return df_out


def load_all_locations():
    """
    加载全部4个风电场数据，合并为一个大数据集

    返回:
        合并后的DataFrame
    """
    dfs = []
    for loc in range(1, 5):
        try:
            df = load_real_data(loc)
            dfs.append(df)
        except FileNotFoundError:
            continue

    if not dfs:
        raise FileNotFoundError("未找到任何风电场数据文件！请先下载数据集。")

    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.sort_values('时间').reset_index(drop=True)
    print(f"[数据加载] 合并全部风电场: {len(combined)} 条记录")
    return combined


def get_feature_columns():
    """返回特征列名列表（中文）"""
    return FEATURE_NAMES_CN


def get_target_column():
    """返回目标列名"""
    return TARGET_COL_CN


# ============================================================
#  数据清洗与预处理（保留原项目逻辑，适配真实数据）
# ============================================================

def detect_outliers_iqr(data, column):
    """箱线图法(IQR)检测异常值"""
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = data[(data[column] < lower) | (data[column] > upper)]
    return outliers, lower, upper


def detect_outliers_3sigma(data, column):
    """3σ原则检测异常值"""
    mean = data[column].mean()
    std = data[column].std()
    lower = mean - 3 * std
    upper = mean + 3 * std
    outliers = data[(data[column] < lower) | (data[column] > upper)]
    return outliers, lower, upper


def clean_data(df, method='interpolate'):
    """
    数据清洗：缺失值填充 + 异常值处理

    参数:
        df: 原始DataFrame（含中文列名）
        method: 'interpolate' 插值法 / 'mean' 均值填充

    返回:
        清洗后的DataFrame
    """
    df = df.copy()

    # 只处理数值列
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    # 缺失值填充
    if method == 'interpolate':
        df[numeric_cols] = df[numeric_cols].interpolate(method='linear')
        df[numeric_cols] = df[numeric_cols].bfill().ffill()
    else:
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

    # 异常值处理（用3σ原则，替换为边界值）
    outlier_cols = [c for c in get_feature_columns() + [get_target_column()] if c in df.columns]
    for col in outlier_cols:
        mean = df[col].mean()
        std = df[col].std()
        lower = mean - 3 * std
        upper = mean + 3 * std
        df[col] = df[col].clip(lower, upper)

    return df


def normalize_data(df, feature_cols, target_col, scaler_type='minmax'):
    """
    数据归一化

    参数:
        df: 清洗后的DataFrame
        feature_cols: 特征列名列表
        target_col: 目标列名
        scaler_type: 'minmax' Min-Max归一化 / 'standard' Z-score标准化

    返回:
        scaled_features (np.array), scaled_target (np.array),
        feature_scaler, target_scaler
    """
    if scaler_type == 'minmax':
        feature_scaler = MinMaxScaler(feature_range=(0, 1))
        target_scaler = MinMaxScaler(feature_range=(0, 1))
    else:
        feature_scaler = StandardScaler()
        target_scaler = StandardScaler()

    scaled_features = feature_scaler.fit_transform(df[feature_cols])
    scaled_target = target_scaler.fit_transform(df[[target_col]])

    return scaled_features, scaled_target, feature_scaler, target_scaler


def create_sequences(features, target, seq_length, pred_steps=(1, 2, 4, 16)):
    """
    构建监督学习序列

    参数:
        features: 归一化后的特征 (n_samples, n_features)
        target: 归一化后的目标 (n_samples, 1)
        seq_length: 输入序列长度（时间步数，如24=24小时）
        pred_steps: 预测步长列表
                    (1=1小时, 2=2小时, 4=4小时, 16=16小时)
                    注：真实数据为每小时采样，步长含义与15分钟数据不同

    返回:
        X (n_sequences, seq_length, n_features)
        y (n_sequences, len(pred_steps))
    """
    X, y = [], []

    max_step = max(pred_steps)
    for i in range(len(features) - seq_length - max_step):
        X.append(features[i:i + seq_length])
        # 取每个预测步长的目标值
        y.append([target[i + seq_length + step - 1][0] for step in pred_steps])

    return np.array(X), np.array(y)


# ============================================================
#  数据采样工具（大数据集可采样子集加速训练）
# ============================================================

def sample_data(df, n_samples=None, random_state=42):
    """
    从大数据集中随机采样指定条数（用于快速演示/训练）

    参数:
        df: 原始DataFrame
        n_samples: 采样条数，None则返回全部
        random_state: 随机种子

    返回:
        采样后的DataFrame（保持时间顺序）
    """
    if n_samples is None or n_samples >= len(df):
        return df.copy()

    # 随机选择起始点，保证连续时间序列
    np.random.seed(random_state)
    max_start = len(df) - n_samples
    start_idx = np.random.randint(0, max_start + 1)
    return df.iloc[start_idx:start_idx + n_samples].reset_index(drop=True)
