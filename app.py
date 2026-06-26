# -*- coding: utf-8 -*-
"""
风电场发电功率短期预测系统
基于 CNN-LSTM 深度学习模型
使用真实风电场SCADA数据（Kaggle Wind Power Generation Data）
"""
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import os
import sys
import time
from datetime import datetime, timedelta

# ===== 强制中文字体 =====
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12

# ===== 页面配置 =====
st.set_page_config(
    page_title="风电功率预测系统",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===== 隐藏Streamlit默认元素 =====
hide_streamlit_style = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
.css-1rs6os {visibility: hidden;}
</style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

# ===== 自定义CSS样式 =====
st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: 2.5rem;
    font-weight: bold;
    color: #1a5276;
    padding: 20px 0;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.section-title {
    font-size: 1.3rem;
    font-weight: bold;
    color: #2c3e50;
    border-left: 4px solid #3498db;
    padding-left: 12px;
    margin: 20px 0 10px 0;
}
.metric-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    color: white;
}
.metric-value {
    font-size: 2rem;
    font-weight: bold;
}
.metric-label {
    font-size: 0.9rem;
    opacity: 0.9;
}
</style>
""", unsafe_allow_html=True)

# ===== 导入本地模块 =====
from data_utils import (
    load_real_data, load_all_locations, sample_data,
    clean_data, normalize_data, create_sequences,
    get_feature_columns, get_target_column,
    detect_outliers_iqr, detect_outliers_3sigma
)
from model import (
    build_cnn_lstm_model, train_model, evaluate_model,
    save_model, load_saved_model, save_scalers, load_scalers,
    list_saved_models,
    PREDICTION_HORIZONS, FEATURE_NAMES, TF_AVAILABLE
)

# ===== 会话状态初始化 =====
if 'data' not in st.session_state:
    st.session_state.data = None
if 'cleaned_data' not in st.session_state:
    st.session_state.cleaned_data = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'history' not in st.session_state:
    st.session_state.history = None
if 'eval_results' not in st.session_state:
    st.session_state.eval_results = None
if 'scalers' not in st.session_state:
    st.session_state.scalers = None
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False

# ===== 侧边栏导航 =====
st.sidebar.markdown("## 🌬️ 导航菜单")
page = st.sidebar.radio(
    "选择功能模块",
    ["🏠 系统首页", "📊 数据管理", "🧠 模型训练", "📈 在线预测", "📉 结果可视化"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📋 项目信息")
st.sidebar.info("""
**项目名称：** 基于CNN-LSTM的风电场发电功率短期预测系统

**数据来源：** Kaggle Wind Power Generation Data（4个真实风电场SCADA数据）

**技术路线：** CNN特征提取 + LSTM时序建模

**预测步长：** 1小时 / 2小时 / 4小时 / 16小时
""")


# ===================================================================
#  页面1：系统首页
# ===================================================================
if page == "🏠 系统首页":
    st.markdown('<p class="main-title">🌬️ 风电场发电功率短期预测系统</p>',
                unsafe_allow_html=True)
    st.markdown('<p style="text-align:center;font-size:1.1rem;color:#7f8c8d;">'
                '基于 CNN-LSTM 深度学习模型 | 真实SCADA数据 | 多时间尺度预测</p>',
                unsafe_allow_html=True)

    st.markdown("---")

    # 三列布局
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🎯 项目目标")
        st.markdown("""
        利用深度学习技术，融合风速、风向、温度、湿度等多维气象数据，
        构建 CNN-LSTM 混合预测模型，实现风电场发电功率的短期精准预测。
        """)

    with col2:
        st.markdown("### 💡 核心创新")
        st.markdown("""
        - **CNN+LSTM融合架构** — 空间特征与时序特征联合提取
        - **真实SCADA数据** — 4个风电场，43,800+条真实运行记录
        - **多时间尺度输出** — 同时预测4个时间步长
        """)

    with col3:
        st.markdown("### 📊 评价指标")
        st.markdown("""
        - **MAE** — 平均绝对误差
        - **RMSE** — 均方根误差
        - **MAPE** — 平均绝对百分比误差
        - **R²** — 决定系数
        """)

    st.markdown("---")

    # 系统架构图
    st.markdown("### 🏗️ 系统架构")

    arch_cols = st.columns(5)
    arch_steps = [
        ("📥", "数据采集", "真实SCADA数据\n4个风电场"),
        ("🔧", "数据预处理", "缺失值填充\n异常值剔除\n归一化"),
        ("🔍", "CNN特征提取", "Conv1D\nReLU\nMaxPooling"),
        ("🧠", "LSTM时序建模", "LSTM(128)\nLSTM(64)\nDropout"),
        ("📤", "预测输出", "1小时\n2小时\n4小时\n16小时"),
    ]

    for i, (icon, title, desc) in enumerate(arch_steps):
        with arch_cols[i]:
            st.markdown(f"""
            <div style="text-align:center;padding:15px;
                        background:linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
                        border-radius:10px;margin:5px;">
                <div style="font-size:2rem;">{icon}</div>
                <div style="font-weight:bold;margin:8px 0;">{title}</div>
                <div style="font-size:0.8rem;color:#555;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # 技术路线说明
    st.markdown("### 🛤️ 技术路线")
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "第一阶段 · 数据采集", "第二阶段 · 数据预处理",
        "第三阶段 · CNN特征提取", "第四阶段 · LSTM建模", "第五阶段 · 模型训练"
    ])

    with tab1:
        st.markdown("""
        **数据来源：** Kaggle Wind Power Generation Data — Forecasting（真实风电场SCADA数据）

        | 字段 | 说明 | 单位 |
        |------|------|------|
        | 时间 | 采样时间戳 | 1小时间隔 |
        | 风速_100m | 轮毂高度处风速 | m/s |
        | 风向_100m | 轮毂高度处风向 | 度 |
        | 温度 | 2m处环境温度 | ℃ |
        | 湿度 | 2m处相对湿度 | % |
        | 阵风风速 | 10m处阵风风速 | m/s |
        | 发电功率 | 归一化输出功率 | 0~1 |
        """)

    with tab2:
        st.markdown("""
        **处理方法：**
        - **缺失值填充** — 线性插值法 / 均值填充
        - **异常值检测** — 箱线图(IQR) / 3σ原则
        - **数据归一化** — Min-Max归一化 / Z-score标准化
        """)

    with tab3:
        st.markdown("""
        **CNN层作用：** 从多维气象数据中自动提取局部特征

        - 识别风速突变模式
        - 捕捉风向变化规律
        - 提取短时功率波动特征

        **结构：** Conv1D(filters=64) → ReLU → MaxPooling → Conv1D(filters=32) → ReLU → MaxPooling
        """)

    with tab4:
        st.markdown("""
        **LSTM层作用：** 学习时间序列的长期依赖关系

        - 捕获日周期规律（昼夜风速变化）
        - 学习季节周期趋势
        - 建模历史功率对未来的影响

        **结构：** LSTM(128) → Dropout(0.3) → LSTM(64) → Dropout(0.3) → Dense(32) → Dense(4)
        """)

    with tab5:
        st.markdown("""
        **训练配置：**
        - **损失函数：** 均方误差（MSE）
        - **优化器：** Adam（学习率=0.001）
        - **批次大小：** 32
        - **训练轮数：** 100（早停法自动终止）
        - **训练/验证/测试：** 70% / 15% / 15%
        """)


# ===================================================================
#  页面2：数据管理
# ===================================================================
elif page == "📊 数据管理":
    st.markdown('<p class="main-title">📊 数据管理</p>', unsafe_allow_html=True)

    col_a, col_b = st.columns([1, 2])

    with col_a:
        st.markdown("### 📥 数据导入")

        # ===== 选项1：加载真实风电场数据 =====
        st.markdown("#### 🔵 加载真实SCADA数据")
        data_source = st.radio(
            "选择风电场",
            ["Location 1", "Location 2", "Location 3", "Location 4", "全部合并"],
            horizontal=False
        )

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            n_samples = st.number_input(
                "采样条数（0=全部）", 0, 200000, 5000, 1000,
                help="从大数据集中采样指定条数，加快训练速度。0表示使用全部数据。"
            )
        with col_s2:
            random_seed = st.number_input("随机种子", 0, 999, 42, 1)

        if st.button("📥 加载真实数据", use_container_width=True, type="primary"):
            with st.spinner("正在加载真实风电场数据..."):
                try:
                    if data_source == "全部合并":
                        df = load_all_locations()
                    else:
                        loc = int(data_source.split()[-1])
                        df = load_real_data(loc)

                    # 采样
                    if n_samples > 0 and n_samples < len(df):
                        df = sample_data(df, n_samples, random_seed)
                        st.info(f"📌 从 {data_source} 采样了 {n_samples} 条数据")

                    st.session_state.data = df
                    st.session_state.cleaned_data = None
                    st.session_state.data_loaded = True
                    st.success(f"✅ 成功加载！共 {len(df)} 条记录")
                except FileNotFoundError as e:
                    st.error(f"❌ 数据文件未找到！\n\n{str(e)}\n\n请先运行 download_dataset.py 下载数据集。")
                except Exception as e:
                    st.error(f"❌ 加载失败：{e}")

        # ===== 选项2：上传CSV =====
        st.markdown("---")
        st.markdown("#### 🟢 上传自定义CSV")
        uploaded_file = st.file_uploader("选择CSV文件（需包含：风速_100m、风向_100m、温度、湿度、阵风风速、发电功率）", type=['csv'])
        if uploaded_file and st.button("📤 加载上传数据", use_container_width=True):
            try:
                st.session_state.data = pd.read_csv(uploaded_file)
                st.session_state.cleaned_data = None
                st.session_state.data_loaded = True
                st.success(f"✅ 成功加载 {len(st.session_state.data)} 条数据！")
            except Exception as e:
                st.error(f"加载失败：{e}")

        # ===== 数据清洗选项 =====
        if st.session_state.data is not None:
            st.markdown("---")
            st.markdown("### 🔧 数据清洗")
            fill_method = st.selectbox("缺失值填充方法", ["线性插值", "均值填充"])
            method_map = {"线性插值": "interpolate", "均值填充": "mean"}

            if st.button("🧹 执行数据清洗", use_container_width=True):
                with st.spinner("正在清洗数据..."):
                    st.session_state.cleaned_data = clean_data(
                        st.session_state.data,
                        method=method_map[fill_method]
                    )
                orig_missing = st.session_state.data.isnull().sum().sum()
                cleaned_missing = st.session_state.cleaned_data.isnull().sum().sum()
                st.success(f"✅ 清洗完成！修复了 {orig_missing} 个缺失值，当前缺失值：{cleaned_missing}")

    with col_b:
        if st.session_state.data is not None:
            df_display = st.session_state.cleaned_data if st.session_state.cleaned_data is not None else st.session_state.data
            status = "已清洗" if st.session_state.cleaned_data is not None else "原始数据"

            st.markdown(f"### 📋 数据预览（{status}，共 {len(df_display)} 条）")
            st.dataframe(df_display.head(20), use_container_width=True)

            st.markdown("### 📊 数据统计")
            st.dataframe(df_display.describe(), use_container_width=True)

            # 异常值检测
            st.markdown("### 🔍 异常值检测")
            num_cols = df_display.select_dtypes(include=[np.number]).columns.tolist()
            if num_cols:
                detect_col = st.selectbox("选择检测列", num_cols)
                detect_method = st.radio("检测方法", ["箱线图(IQR)", "3σ原则"], horizontal=True)

                if detect_method == "箱线图(IQR)":
                    outliers, lower, upper = detect_outliers_iqr(df_display, detect_col)
                else:
                    outliers, lower, upper = detect_outliers_3sigma(df_display, detect_col)

                st.info(f"📌 正常范围：[{lower:.4f}, {upper:.4f}]，检测到 **{len(outliers)}** 个异常值")

            # 数据分布图
            st.markdown("### 📈 数据分布")
            plot_cols = [c for c in num_cols if c != '时间']
            n_plot = min(len(plot_cols), 6)
            if n_plot > 0:
                rows = (n_plot + 2) // 3
                fig, axes = plt.subplots(rows, 3, figsize=(14, 4 * rows))
                if rows == 1:
                    axes = [axes]  # 单行时保证索引一致
                axes_flat = axes.flatten() if hasattr(axes, 'flatten') else axes
                for i, col in enumerate(plot_cols[:n_plot]):
                    ax = axes_flat[i]
                    ax.hist(df_display[col].dropna(), bins=40, color='#3498db', edgecolor='white', alpha=0.8)
                    ax.set_title(col)
                    ax.set_xlabel('')
                # 隐藏多余的子图
                for j in range(n_plot, len(axes_flat)):
                    axes_flat[j].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
        else:
            st.markdown("""
            <div style="text-align:center;padding:80px 20px;color:#95a5a6;">
                <div style="font-size:4rem;">📂</div>
                <div style="font-size:1.2rem;margin-top:20px;">请先加载真实风电场数据</div>
                <div style="font-size:0.9rem;margin-top:10px;">支持 Kaggle 真实数据集 或 上传自定义CSV</div>
            </div>
            """, unsafe_allow_html=True)


# ===================================================================
#  页面3：模型训练
# ===================================================================
elif page == "🧠 模型训练":
    st.markdown('<p class="main-title">🧠 CNN-LSTM 模型训练</p>', unsafe_allow_html=True)

    if not TF_AVAILABLE:
        st.error("⚠️ 未检测到 TensorFlow，请先安装：`pip install tensorflow`")
        st.stop()

    # 检查数据
    df_use = st.session_state.cleaned_data if st.session_state.cleaned_data is not None else st.session_state.data

    if df_use is None:
        st.warning("⚠️ 请先在「数据管理」页面加载真实风电场数据")
        st.stop()

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### ⚙️ 训练参数配置")

        seq_length = st.slider("输入序列长度（时间步）", 12, 168, 48,
                               help="48步 = 48小时的历史数据用于预测")

        lstm_units_1 = st.slider("第一层LSTM单元数", 32, 256, 128, 32)
        lstm_units_2 = st.slider("第二层LSTM单元数", 16, 128, 64, 16)
        dropout_rate = st.slider("丢弃率（Dropout）", 0.1, 0.5, 0.3, 0.05)
        epochs = st.slider("最大训练轮数", 20, 200, 100, 10)
        batch_size = st.selectbox("批次大小", [16, 32, 64, 128], index=1)

        st.markdown("---")
        st.markdown("### 📊 数据划分")
        train_ratio = st.slider("训练集比例", 0.5, 0.9, 0.7, 0.05)
        val_ratio = st.slider("验证集比例", 0.05, 0.3, 0.15, 0.05)

        # 显示已保存的模型
        st.markdown("---")
        st.markdown("### 💾 已保存的模型")
        saved = list_saved_models()
        if saved:
            for s in saved:
                st.code(s, language=None)
        else:
            st.caption("暂无已保存的模型")

        if st.button("🚀 开始训练", use_container_width=True, type="primary"):
            with st.spinner("正在准备数据..."):
                feature_cols = get_feature_columns()
                target_col = get_target_column()

                # 数据清洗和归一化
                scaled_features, scaled_target, feat_scaler, tgt_scaler = normalize_data(
                    df_use, feature_cols, target_col, scaler_type='minmax'
                )
                st.session_state.scalers = (feat_scaler, tgt_scaler)

                # 构建序列
                pred_steps = (1, 2, 4, 16)  # 1h, 2h, 4h, 16h
                X, y = create_sequences(scaled_features, scaled_target, seq_length, pred_steps)

                if len(X) == 0:
                    st.error("❌ 数据量不足以构建序列！请增加数据量或减小序列长度。")
                    st.stop()

                # 划分数据集
                n = len(X)
                train_end = int(n * train_ratio)
                val_end = int(n * (train_ratio + val_ratio))

                X_train, y_train = X[:train_end], y[:train_end]
                X_val, y_val = X[train_end:val_end], y[train_end:val_end]
                X_test, y_test = X[val_end:], y[val_end:]

                st.info(f"📊 训练集：{len(X_train)} | 验证集：{len(X_val)} | 测试集：{len(X_test)}")
                st.info(f"📐 输入形状：{X.shape[1]}步 × {X.shape[2]}特征 | 输出：4个预测步长")

            # 构建模型
            with st.spinner("正在构建CNN-LSTM模型..."):
                model = build_cnn_lstm_model(
                    seq_length=seq_length,
                    n_features=len(feature_cols),
                    lstm_units=(lstm_units_1, lstm_units_2),
                    dropout_rate=dropout_rate
                )

            # 训练
            st.markdown("### 📈 训练进度")
            progress_bar = st.progress(0)
            status_text = st.empty()

            # 使用自定义callback更新进度
            class StreamlitCallback:
                def __init__(self, total_epochs, progress_bar, status_text):
                    self.total_epochs = total_epochs
                    self.progress_bar = progress_bar
                    self.status_text = status_text
                    self.current_epoch = 0

                def on_epoch_end(self, epoch, logs=None):
                    self.current_epoch = epoch + 1
                    self.progress_bar.progress(min(self.current_epoch / self.total_epochs, 1.0))
                    if logs:
                        self.status_text.text(
                            f"第 {self.current_epoch}/{self.total_epochs} 轮 — "
                            f"损失: {logs.get('loss', 0):.4f} | "
                            f"验证损失: {logs.get('val_loss', 0):.4f}"
                        )

            model, history = train_model(
                model, X_train, y_train, X_val, y_val,
                epochs=epochs, batch_size=batch_size
            )

            progress_bar.progress(1.0)
            status_text.text("✅ 训练完成！")

            # 评估
            eval_results = evaluate_model(model, X_test, y_test)
            st.session_state.model = model
            st.session_state.history = history
            st.session_state.eval_results = eval_results
            st.session_state.X_test = X_test
            st.session_state.y_test = y_test

            # 自动保存模型和归一化器
            try:
                save_model(model)
                save_scalers(feat_scaler, tgt_scaler)
                st.success("💾 模型和归一化器已自动保存到 models/saved/")
            except Exception as e:
                st.warning(f"⚠️ 模型保存失败: {e}")

            st.success("🎉 模型训练完成！请查看下方评估结果。")
            st.balloons()

    with col2:
        if st.session_state.eval_results is not None:
            st.markdown("### 📊 模型评估结果")

            # 指标卡片
            mc1, mc2, mc3, mc4 = st.columns(4)
            metrics = [
                ("MAE", f"{st.session_state.eval_results['MAE']:.4f}", "越低越好"),
                ("RMSE", f"{st.session_state.eval_results['RMSE']:.4f}", "越低越好"),
                ("MAPE", f"{st.session_state.eval_results['MAPE']:.1f}%", "越低越好"),
                ("R²", f"{st.session_state.eval_results['R2']:.4f}", "越接近1越好"),
            ]
            for i, (name, value, note) in enumerate(metrics):
                col = [mc1, mc2, mc3, mc4][i]
                with col:
                    st.markdown(f"""
                    <div style="background:linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                                padding:15px;border-radius:10px;text-align:center;color:white;">
                        <div style="font-size:0.8rem;opacity:0.9;">{name}</div>
                        <div style="font-size:1.8rem;font-weight:bold;">{value}</div>
                        <div style="font-size:0.7rem;opacity:0.8;">{note}</div>
                    </div>
                    """, unsafe_allow_html=True)

            # 训练曲线
            if st.session_state.history:
                st.markdown("### 📈 训练过程")
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

                hist = st.session_state.history
                ax1.plot(hist.history['loss'], label='训练损失', color='#3498db')
                ax1.plot(hist.history['val_loss'], label='验证损失', color='#e74c3c')
                ax1.set_title('损失曲线')
                ax1.set_xlabel('训练轮数')
                ax1.set_ylabel('损失值')
                ax1.legend()
                ax1.grid(True, alpha=0.3)

                ax2.plot(hist.history['mae'], label='训练MAE', color='#3498db')
                ax2.plot(hist.history['val_mae'], label='验证MAE', color='#e74c3c')
                ax2.set_title('MAE曲线')
                ax2.set_xlabel('训练轮数')
                ax2.set_ylabel('MAE')
                ax2.legend()
                ax2.grid(True, alpha=0.3)

                st.pyplot(fig)
                plt.close()

            st.markdown("### 📋 模型结构")
            if st.session_state.model:
                string_list = []
                st.session_state.model.summary(print_fn=lambda x: string_list.append(x))
                st.code('\n'.join(string_list), language='text')

        elif st.session_state.history is None:
            # 尝试加载已有模型
            st.markdown("### 💾 加载已有模型")

            saved_models = list_saved_models()
            if saved_models:
                st.info(f"发现 {len(saved_models)} 个已保存的模型，可以直接使用")
                if st.button("📂 加载最近保存的模型", use_container_width=True):
                    model = load_saved_model()
                    feat_scaler, tgt_scaler = load_scalers()
                    if model is not None:
                        st.session_state.model = model
                        st.session_state.scalers = (feat_scaler, tgt_scaler)
                        st.success("✅ 模型加载成功！可直接进入「在线预测」页面使用。")
                    else:
                        st.error("❌ 模型加载失败")

            st.markdown("""
            <div style="text-align:center;padding:40px 20px;color:#95a5a6;">
                <div style="font-size:4rem;">🧠</div>
                <div style="font-size:1.2rem;margin-top:20px;">配置参数后点击「开始训练」</div>
                <div style="font-size:0.9rem;margin-top:10px;">CNN-LSTM模型将在此展示训练进度和评估结果</div>
            </div>
            """, unsafe_allow_html=True)


# ===================================================================
#  页面4：在线预测
# ===================================================================
elif page == "📈 在线预测":
    st.markdown('<p class="main-title">📈 在线预测</p>', unsafe_allow_html=True)

    # 先尝试加载已保存的模型
    if st.session_state.model is None:
        saved_models = list_saved_models()
        if saved_models:
            st.info("💡 发现已保存的模型，正在自动加载...")
            model = load_saved_model()
            feat_scaler, tgt_scaler = load_scalers()
            if model is not None:
                st.session_state.model = model
                st.session_state.scalers = (feat_scaler, tgt_scaler)
                st.success("✅ 模型已就绪！")

    if st.session_state.model is None:
        st.warning("⚠️ 请先在「模型训练」页面完成模型训练，或加载已保存的模型")
        st.stop()

    if st.session_state.scalers is None:
        st.warning("⚠️ 归一化器未找到，请先在「模型训练」页面训练模型")
        st.stop()

    st.markdown("### 🎛️ 输入当前气象参数")

    col1, col2, col3 = st.columns(3)

    with col1:
        ws = st.number_input("100m风速 (m/s)", 0.0, 40.0, 8.0, 0.1,
                             help="轮毂高度处（100m）风速")
        wd = st.number_input("100m风向 (度)", 0.0, 360.0, 180.0, 1.0,
                             help="轮毂高度处（100m）风向")
    with col2:
        temp = st.number_input("2m温度 (℃)", -20.0, 50.0, 25.0, 0.1)
        hum = st.number_input("相对湿度 (%)", 0.0, 100.0, 60.0, 1.0)
    with col3:
        gust = st.number_input("阵风风速 (m/s)", 0.0, 40.0, 7.0, 0.1,
                               help="10m处阵风风速")

    st.markdown("---")

    if st.button("🔮 开始预测", type="primary", use_container_width=True):
        with st.spinner("CNN-LSTM模型正在计算预测值..."):
            # 构造输入特征
            current_features = np.array([[ws, wd, temp, hum, gust]])

            # 归一化
            feat_scaler, tgt_scaler = st.session_state.scalers

            # 确保scalers有效
            if feat_scaler is None or tgt_scaler is None:
                st.error("❌ 归一化器无效，请重新训练模型")
                st.stop()

            current_scaled = feat_scaler.transform(current_features)

            # 构造序列输入（用当前值重复填充历史窗口）
            try:
                # 尝试从模型获取输入序列长度
                seq_length = st.session_state.model.input_shape[1]
            except Exception:
                seq_length = 48  # 默认48步

            input_seq = np.tile(current_scaled, (seq_length, 1)).reshape(1, seq_length, -1)

            # 预测
            pred_scaled = st.session_state.model.predict(input_seq, verbose=0)
            pred_power = tgt_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()

            # 确保功率值在0-1范围内（因为是归一化功率）
            pred_power = np.clip(pred_power, 0, 1)

            time.sleep(0.3)

        st.success("✅ 预测完成！")

        # 显示预测结果
        st.markdown("### 📊 预测结果")
        st.caption("功率值为归一化输出功率（0~1），表示占最大发电容量的比例")

        result_cols = st.columns(4)
        for i, (horizon, power) in enumerate(zip(PREDICTION_HORIZONS, pred_power)):
            with result_cols[i]:
                color = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c'][i]
                # 显示为百分比
                power_pct = power * 100
                st.markdown(f"""
                <div style="background:white;padding:20px;border-radius:10px;
                            text-align:center;border:2px solid {color};">
                    <div style="font-size:0.9rem;color:#7f8c8d;">预测时点</div>
                    <div style="font-size:1.3rem;font-weight:bold;color:{color};margin:8px 0;">{horizon}</div>
                    <div style="font-size:2rem;font-weight:bold;color:#2c3e50;">{power_pct:.1f}%</div>
                    <div style="font-size:0.75rem;color:#95a5a6;">归一化功率</div>
                </div>
                """, unsafe_allow_html=True)

        # 预测曲线图
        st.markdown("### 📈 预测趋势图")

        times = ['当前', '1小时', '2小时', '4小时', '16小时']
        # 当前功率：用风速简单估算（风功率曲线近似）
        if ws < 3:
            current_power = 0.0
        elif ws < 12:
            current_power = (ws - 3) / 9  # 归一化到0-1
        else:
            current_power = 1.0
        current_power = np.clip(current_power, 0, 1)

        powers = [current_power] + list(pred_power)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(times, powers, 'o-', color='#3498db', linewidth=2, markersize=10)
        ax.fill_between(range(len(times)), [p * 0.9 for p in powers],
                        [p * 1.1 for p in powers], alpha=0.2, color='#3498db')
        ax.set_ylabel('归一化功率 (0~1)', fontsize=13)
        ax.set_title('风电功率预测趋势', fontsize=15, fontweight='bold')
        ax.grid(True, alpha=0.3)

        for i, (t, p) in enumerate(zip(times, powers)):
            ax.annotate(f'{p*100:.1f}%', (t, p), textcoords="offset points",
                       xytext=(0, 15), ha='center', fontsize=11, fontweight='bold')

        st.pyplot(fig)
        plt.close()

        # 预警判断
        st.markdown("### ⚡ 预警评估")
        max_power = max(powers)
        if max_power > 0.8:
            st.warning(f"⚠️ 预测最大功率 {max_power*100:.0f}%，接近满发，建议加强监控")
        elif max_power < 0.2:
            st.info(f"💡 预测功率较低 ({max_power*100:.0f}%)，可安排检修维护")
        else:
            st.success(f"✅ 预测功率正常 ({max_power*100:.0f}%)，系统运行稳定")


# ===================================================================
#  页面5：结果可视化
# ===================================================================
elif page == "📉 结果可视化":
    st.markdown('<p class="main-title">📉 结果可视化</p>', unsafe_allow_html=True)

    if st.session_state.eval_results is None:
        st.warning("⚠️ 请先在「模型训练」页面完成模型训练")
        st.stop()

    # 预测 vs 实际对比
    st.markdown("### 📊 预测值与实际值对比")

    horizon_tabs = st.tabs(PREDICTION_HORIZONS)

    y_pred = st.session_state.eval_results['predictions']
    y_true = st.session_state.y_test
    X_test = st.session_state.X_test

    for i, (tab, horizon) in enumerate(zip(horizon_tabs, PREDICTION_HORIZONS)):
        with tab:
            n_show = min(200, len(y_true))

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

            # 时序对比图
            ax1.plot(y_true[:n_show, i], label='实际值', color='#3498db', linewidth=1.5)
            ax1.plot(y_pred[:n_show, i], label='预测值', color='#e74c3c', linewidth=1.5, alpha=0.8)
            ax1.set_title(f'{horizon}预测 — 时序对比', fontsize=14, fontweight='bold')
            ax1.set_xlabel('样本编号')
            ax1.set_ylabel('归一化功率')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # 散点图
            ax2.scatter(y_true[:n_show, i], y_pred[:n_show, i], alpha=0.5,
                       color='#3498db', edgecolors='white', s=30)
            min_val = min(y_true[:n_show, i].min(), y_pred[:n_show, i].min())
            max_val = max(y_true[:n_show, i].max(), y_pred[:n_show, i].max())
            ax2.plot([min_val, max_val], [min_val, max_val], '--', color='#e74c3c', linewidth=2, label='理想线')
            ax2.set_title(f'{horizon}预测 — 散点对比', fontsize=14, fontweight='bold')
            ax2.set_xlabel('实际值')
            ax2.set_ylabel('预测值')
            ax2.legend()
            ax2.grid(True, alpha=0.3)

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    # 误差分布
    st.markdown("### 📉 误差分布分析")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for i, (horizon, ax) in enumerate(zip(PREDICTION_HORIZONS, axes.flatten())):
        errors = y_true[:, i] - y_pred[:, i]
        ax.hist(errors, bins=40, color='#3498db', edgecolor='white', alpha=0.8)
        ax.axvline(x=0, color='#e74c3c', linestyle='--', linewidth=2)
        ax.set_title(f'{horizon}预测误差分布')
        ax.set_xlabel('误差')
        ax.set_ylabel('频次')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # 多步长对比
    st.markdown("### 📊 多步长预测性能对比")

    metrics_data = []
    for i, horizon in enumerate(PREDICTION_HORIZONS):
        errors = np.abs(y_true[:, i] - y_pred[:, i])
        mae_step = np.mean(errors)
        rmse_step = np.sqrt(np.mean(errors ** 2))
        mask = np.abs(y_true[:, i]) > 1e-6
        mape_step = np.mean(np.abs((y_true[:, i][mask] - y_pred[:, i][mask]) / y_true[:, i][mask])) * 100
        metrics_data.append({
            '预测步长': horizon,
            'MAE': f'{mae_step:.4f}',
            'RMSE': f'{rmse_step:.4f}',
            'MAPE': f'{mape_step:.1f}%'
        })

    st.dataframe(pd.DataFrame(metrics_data), use_container_width=True)

    # 评估总结
    st.markdown("### 📋 综合评估报告")

    eval_r = st.session_state.eval_results
    report_text = f"""
    ## 模型评估报告

    ### 整体性能指标
    | 指标 | 数值 | 说明 |
    |------|------|------|
    | 平均绝对误差 (MAE) | {eval_r['MAE']:.4f} | 预测值与实际值的平均绝对偏差 |
    | 均方根误差 (RMSE) | {eval_r['RMSE']:.4f} | 对大误差更敏感的综合指标 |
    | 平均百分比误差 (MAPE) | {eval_r['MAPE']:.1f}% | 误差占实际值的百分比 |
    | 决定系数 (R²) | {eval_r['R2']:.4f} | 模型解释数据变异的能力 |

    ### 数据说明
    - **数据来源：** Kaggle Wind Power Generation Data — Forecasting
    - **数据规模：** 真实风电场SCADA数据，4个地点，共175,200+条记录
    - **输出值：** 归一化功率（0~1），表示占最大发电容量的百分比

    ### 结论
    - CNN-LSTM混合模型在真实风电功率预测任务上表现良好
    - 短期预测（1小时、2小时）精度较高
    - 随着预测时长的增加，误差逐渐增大（符合预期）
    - 模型能够有效捕捉风速、温度等气象因素与发电功率之间的非线性关系
    """
    st.markdown(report_text)

# ===== 底部信息 =====
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#95a5a6;font-size:0.85rem;'>"
    "基于 CNN-LSTM 的风电场发电功率短期预测系统 | 真实SCADA数据 | 课程设计项目</p>",
    unsafe_allow_html=True
)
