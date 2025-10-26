"""
模型包
包含CNN-BiLSTM混合模型定义
"""

from .cnn_bilstm import CNNBiLSTM, create_model

__all__ = [
    'CNNBiLSTM',
    'create_model',
]

