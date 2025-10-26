# CNN-BiLSTM NIR光谱葡萄糖浓度预测系统

## 项目简介

本项目实现了基于**卷积神经网络（CNN）**和**双向长短时记忆网络（Bi-LSTM）**的混合深度学习模型，用于**近红外（NIR）光谱葡萄糖浓度预测**。

### 核心特点

- **混合模型架构**: CNN提取局部峰值特征 + Bi-LSTM捕捉长程依赖关系
- **近红外光谱分析**: 处理1100-2500 nm波长范围的NIR光谱数据
- **单任务回归**: 精确预测葡萄糖溶液浓度 (mg/dL)
- **十折交叉验证**: 确保模型泛化能力和鲁棒性
- **完整工作流**: 数据生成、模型训练、性能评估、预测推理

### 模型架构

```
输入 (700维NIR光谱)
    ↓
CNN模块 (提取局部特征)
    ├─ Conv1D + BatchNorm + ReLU + MaxPool (32通道)
    ├─ Conv1D + BatchNorm + ReLU + MaxPool (64通道)
    └─ Conv1D + BatchNorm + ReLU + MaxPool (128通道)
    ↓
Bi-LSTM模块 (捕捉序列依赖)
    └─ 2层双向LSTM (隐藏维度: 128)
    ↓
全连接层
    ├─ Linear + BatchNorm + ReLU + Dropout
    └─ Linear (输出: 葡萄糖浓度)
```

## 项目结构

```
循环神经网络（RNN/LSTM）对连续谱图特征的识别能力/
│
├── config.py                 # 配置文件（超参数、路径等）
├── train.py                  # 训练脚本（十折交叉验证）
├── predict.py                # 预测脚本（单模型/集成预测）
├── quick_start.py            # 快速开始脚本
├── requirements.txt          # Python依赖包
├── README.md                 # 项目说明（本文件）
├── 使用指南.md               # 详细使用指南
│
├── models/                   # 模型定义
│   ├── __init__.py
│   └── cnn_bilstm.py         # CNN-BiLSTM模型
│
├── data/                     # 数据处理
│   ├── __init__.py
│   └── data_generator.py     # NIR光谱数据生成器
│
├── utils/                    # 工具函数
│   ├── __init__.py
│   ├── dataset.py            # PyTorch数据集类
│   └── metrics.py            # 评估指标
│
├── saved_models/             # 保存的模型文件（训练后生成）
├── results/                  # 训练结果和图表（训练后生成）
└── logs/                     # 日志文件（训练后生成）
```

## 快速开始

### 1. 环境配置

详细的安装步骤请参考 **[使用指南.md](使用指南.md)**

```bash
# 安装依赖
pip install -r requirements.txt
```

### 2. 快速演示

```bash
# 运行快速开始脚本，了解项目基本功能
python quick_start.py
```

### 3. 模型训练

```bash
# 开始十折交叉验证训练
python train.py
```

训练完成后，模型文件保存在 `saved_models/` 目录，训练曲线和结果保存在 `results/` 目录。

### 4. 模型预测

```bash
# 单模型预测
python predict.py --mode single

# 集成预测（使用所有折的模型）
python predict.py --mode ensemble

# 批量预测
python predict.py --mode batch
```

## 技术细节

### 数据集

- **样本数量**: 700个葡萄糖溶液样本
- **光谱维度**: 700个波长点 (1100-2500 nm)
- **浓度范围**: 0-500 mg/dL
- **数据类型**: 模拟NIR光谱数据（带有高斯吸收峰和噪声）

### 模型配置

- **损失函数**: 均方误差 (MSE)
- **优化器**: Adam (学习率: 0.001)
- **批次大小**: 32
- **训练轮数**: 最多100轮（带早停机制）
- **学习率调度**: ReduceLROnPlateau
- **早停耐心值**: 15轮
- **正则化**: BatchNorm + Dropout (0.3)

### 评估指标

- **MSE** (均方误差): 衡量预测误差的平方
- **RMSE** (均方根误差): 与原始单位一致的误差度量
- **MAE** (平均绝对误差): 平均预测偏差
- **R²** (决定系数): 模型解释方差的比例 (越接近1越好)
- **MAPE** (平均绝对百分比误差): 相对误差百分比

## 系统要求

- **操作系统**: Windows / Linux / macOS
- **Python版本**: 3.8, 3.9, 或 3.10
- **内存**: 建议 ≥4GB
- **硬盘空间**: 约500MB（包含环境和模型）
- **GPU**: 可选（默认使用CPU，兼容性更好）

## 详细文档

请参阅 **[使用指南.md](使用指南.md)** 获取：

- 详细的环境安装步骤（Conda / 本地Python）
- 配置说明和参数调整
- 常见问题解答
- 错误排查指南

## 作者与引用

本项目为教学示例，展示了深度学习在光谱分析中的应用。

如果本项目对您的研究或教学有帮助，欢迎引用和分享。

## 许可证

本项目仅供学习和研究使用。

