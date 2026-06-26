# -*- coding: utf-8 -*-
"""
CNN-LSTM 深度学习模型 — 风电功率短期预测
CNN提取局部特征 + LSTM捕获时序依赖
支持模型保存/加载
"""
import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # suppress TF warnings

try:
    from tensorflow.keras.models import Sequential, load_model as tf_load_model
    from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout, Flatten
    from tensorflow.keras.layers import Input, Reshape
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.optimizers import Adam
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


# 模型保存目录
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'saved')


def get_model_save_path(model_name='cnn_lstm_wind_power'):
    """获取模型保存路径（使用 .keras 格式，Keras 3.x 推荐）"""
    os.makedirs(MODEL_DIR, exist_ok=True)
    return os.path.join(MODEL_DIR, f'{model_name}.keras')


def get_scalers_save_path():
    """获取归一化器保存路径"""
    os.makedirs(MODEL_DIR, exist_ok=True)
    return os.path.join(MODEL_DIR, 'scalers.npz')


def build_cnn_lstm_model(seq_length, n_features, lstm_units=(128, 64), dropout_rate=0.3):
    """
    构建 CNN-LSTM 混合模型

    参数:
        seq_length: 输入序列长度（时间步数）
        n_features: 特征数量
        lstm_units: LSTM层单元数
        dropout_rate: Dropout比率

    返回:
        compiled Keras model
    """
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow 未安装，无法构建模型")

    model = Sequential([
        Input(shape=(seq_length, n_features)),

        # === CNN 特征提取层 ===
        Conv1D(filters=64, kernel_size=3, activation='relu', padding='same',
               name='conv1d_1'),
        MaxPooling1D(pool_size=2, name='maxpool_1'),

        Conv1D(filters=32, kernel_size=3, activation='relu', padding='same',
               name='conv1d_2'),
        MaxPooling1D(pool_size=2, name='maxpool_2'),

        # === LSTM 时序建模层 ===
        LSTM(lstm_units[0], return_sequences=True, name='lstm_1'),
        Dropout(dropout_rate, name='dropout_1'),

        LSTM(lstm_units[1], return_sequences=False, name='lstm_2'),
        Dropout(dropout_rate, name='dropout_2'),

        # === 全连接输出层 ===
        Dense(32, activation='relu', name='dense_1'),
        Dense(4, activation='linear', name='output')  # 4个预测步长: 1h, 2h, 4h, 16h
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    return model


def train_model(model, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
    """
    训练模型

    返回:
        model, history
    """
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=1
    )
    return model, history


def save_model(model, model_name='cnn_lstm_wind_power'):
    """
    保存模型到 models/saved/

    参数:
        model: 训练好的Keras模型
        model_name: 模型文件名（不含扩展名）

    返回:
        保存路径
    """
    if not TF_AVAILABLE:
        print("[警告] TensorFlow不可用，无法保存模型")
        return None

    save_path = get_model_save_path(model_name)
    model.save(save_path)
    print(f"[模型保存] 已保存到: {save_path}")
    return save_path


def load_saved_model(model_name='cnn_lstm_wind_power'):
    """
    从 models/saved/ 加载已保存的模型

    参数:
        model_name: 模型文件名（不含扩展名）

    返回:
        Keras模型对象，或None（如果模型不存在）
    """
    if not TF_AVAILABLE:
        print("[警告] TensorFlow不可用，无法加载模型")
        return None

    # 优先查找 .keras 格式，回退到 .h5
    for ext in ['.keras', '.h5']:
        save_path = os.path.join(MODEL_DIR, f'{model_name}{ext}')
        if os.path.isfile(save_path):
            model = tf_load_model(save_path, compile=False)
            # 重新编译模型
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss='mse',
                metrics=['mae']
            )
            print(f"[模型加载] 已加载模型: {save_path}")
            return model

    print(f"[模型加载] 未找到已保存的模型: {model_name}")
    return None


def save_scalers(feature_scaler, target_scaler):
    """
    保存归一化器参数到 models/saved/

    参数:
        feature_scaler: 特征归一化器
        target_scaler: 目标归一化器
    """
    import pickle
    scaler_path = os.path.join(MODEL_DIR, 'scalers.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump({'feature_scaler': feature_scaler, 'target_scaler': target_scaler}, f)
    print(f"[归一化器保存] 已保存到: {scaler_path}")


def load_scalers():
    """
    加载归一化器参数

    返回:
        (feature_scaler, target_scaler) 或 (None, None)
    """
    import pickle
    scaler_path = os.path.join(MODEL_DIR, 'scalers.pkl')
    if not os.path.isfile(scaler_path):
        return None, None
    with open(scaler_path, 'rb') as f:
        data = pickle.load(f)
    return data['feature_scaler'], data['target_scaler']


def list_saved_models():
    """列出所有已保存的模型"""
    if not os.path.isdir(MODEL_DIR):
        return []
    models = [f for f in os.listdir(MODEL_DIR) if f.endswith('.keras') or f.endswith('.h5')]
    return models


def evaluate_model(model, X_test, y_test):
    """评估模型，返回各项指标"""
    y_pred = model.predict(X_test, verbose=0)

    # 计算指标
    mae = np.mean(np.abs(y_test - y_pred))
    rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
    # MAPE (避免除零)
    mask = np.abs(y_test) > 1e-6
    mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100

    # R²
    ss_res = np.sum((y_test - y_pred) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - ss_res / (ss_tot + 1e-10)

    return {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape,
        'R2': r2,
        'predictions': y_pred
    }


# ============================================================
#  标签映射
# ============================================================
# 真实数据为每小时采样，因此预测步长含义不同：
# 1步=1小时, 2步=2小时, 4步=4小时, 16步=16小时
PREDICTION_HORIZONS = ['1小时', '2小时', '4小时', '16小时']

# 特征名称（中文，用于界面显示）
FEATURE_NAMES = ['风速_100m (m/s)', '风向_100m (度)', '温度 (℃)', '湿度 (%)', '阵风风速 (m/s)']
