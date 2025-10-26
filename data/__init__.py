"""
数据包
包含NIR光谱数据生成和加载功能
"""

from .data_generator import NIRDataGenerator, load_or_generate_data

__all__ = [
    'NIRDataGenerator',
    'load_or_generate_data',
]

