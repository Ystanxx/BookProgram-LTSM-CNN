"""
CNN-BiLSTM混合模型定义
用于NIR光谱葡萄糖浓度预测
"""
import torch
import torch.nn as nn
import os
import sys

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class CNNBiLSTM(nn.Module):
    """CNN-BiLSTM混合模型"""
    
    def __init__(self,
                 input_dim=700,
                 cnn_channels=[32, 64, 128],
                 cnn_kernel_sizes=[7, 5, 3],
                 cnn_pool_sizes=[2, 2, 2],
                 lstm_hidden_dim=128,
                 lstm_num_layers=2,
                 lstm_dropout=0.3,
                 bidirectional=True,
                 fc_hidden_dim=64,
                 dropout_rate=0.3):
        """
        初始化CNN-BiLSTM模型
        
        Args:
            input_dim: 输入维度（光谱波长点数）
            cnn_channels: CNN各层通道数
            cnn_kernel_sizes: CNN各层卷积核大小
            cnn_pool_sizes: 各池化层大小
            lstm_hidden_dim: LSTM隐藏层维度
            lstm_num_layers: LSTM层数
            lstm_dropout: LSTM Dropout比率
            bidirectional: 是否使用双向LSTM
            fc_hidden_dim: 全连接隐藏层维度
            dropout_rate: 全连接层Dropout比率
        """
        super(CNNBiLSTM, self).__init__()
        
        self.input_dim = input_dim
        self.lstm_hidden_dim = lstm_hidden_dim
        self.lstm_num_layers = lstm_num_layers
        self.bidirectional = bidirectional
        
        # ==================== CNN特征提取模块 ====================
        self.cnn_layers = nn.ModuleList()
        in_channels = 1  # 输入通道数（单通道光谱）
        current_length = input_dim
        
        for i, (out_channels, kernel_size, pool_size) in enumerate(
            zip(cnn_channels, cnn_kernel_sizes, cnn_pool_sizes)
        ):
            # 卷积块：Conv1d + BatchNorm + ReLU + MaxPool
            cnn_block = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    bias=False
                ),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=pool_size, stride=pool_size)
            )
            self.cnn_layers.append(cnn_block)
            
            in_channels = out_channels
            current_length = current_length // pool_size
        
        self.cnn_out_channels = cnn_channels[-1]
        self.cnn_out_length = current_length
        
        # ==================== Bi-LSTM序列处理模块 ====================
        self.lstm = nn.LSTM(
            input_size=self.cnn_out_channels,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # BiLSTM输出维度
        lstm_output_dim = lstm_hidden_dim * 2 if bidirectional else lstm_hidden_dim
        
        # ==================== 全连接输出模块 ====================
        self.fc_layers = nn.Sequential(
            nn.Linear(lstm_output_dim, fc_hidden_dim),
            nn.BatchNorm1d(fc_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(fc_hidden_dim, 1)  # 输出1个浓度值
        )
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param.data)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param.data)
                    elif 'bias' in name:
                        nn.init.constant_(param.data, 0)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, 1, input_dim)
        
        Returns:
            output: 预测的葡萄糖浓度 (batch_size, 1)
        """
        # CNN特征提取
        for cnn_layer in self.cnn_layers:
            x = cnn_layer(x)
        # x shape: (batch_size, cnn_out_channels, cnn_out_length)
        
        # 调整维度用于LSTM: (batch_size, sequence_length, features)
        # 将通道维度作为特征，长度维度作为序列
        x = x.permute(0, 2, 1)  # (batch_size, cnn_out_length, cnn_out_channels)
        
        # Bi-LSTM处理
        lstm_out, (h_n, c_n) = self.lstm(x)
        # lstm_out shape: (batch_size, sequence_length, lstm_hidden_dim * 2)
        
        # 取最后一个时间步的输出
        if self.bidirectional:
            # 拼接前向和后向的最后隐藏状态
            h_forward = h_n[-2, :, :]  # 前向最后一层
            h_backward = h_n[-1, :, :]  # 后向最后一层
            last_hidden = torch.cat([h_forward, h_backward], dim=1)
        else:
            last_hidden = h_n[-1, :, :]  # 最后一层
        
        # 全连接层输出
        output = self.fc_layers(last_hidden)
        
        return output
    
    def get_model_info(self):
        """获取模型信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        info = {
            'model_name': 'CNN-BiLSTM',
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'input_dim': self.input_dim,
            'cnn_out_channels': self.cnn_out_channels,
            'cnn_out_length': self.cnn_out_length,
            'lstm_hidden_dim': self.lstm_hidden_dim,
            'lstm_num_layers': self.lstm_num_layers,
            'bidirectional': self.bidirectional,
        }
        return info


def create_model(config_dict=None):
    """
    创建CNN-BiLSTM模型的工厂函数
    
    Args:
        config_dict: 配置字典，如果为None则使用默认配置
    
    Returns:
        model: CNN-BiLSTM模型实例
    """
    if config_dict is None:
        config_dict = config.MODEL_CONFIG
    
    model = CNNBiLSTM(
        input_dim=config.INPUT_DIM,
        cnn_channels=config_dict['cnn_channels'],
        cnn_kernel_sizes=config_dict['cnn_kernel_sizes'],
        cnn_pool_sizes=config_dict['cnn_pool_sizes'],
        lstm_hidden_dim=config_dict['lstm_hidden_dim'],
        lstm_num_layers=config_dict['lstm_num_layers'],
        lstm_dropout=config_dict['lstm_dropout'],
        bidirectional=config_dict['bidirectional'],
        fc_hidden_dim=config_dict['fc_hidden_dim'],
        dropout_rate=config_dict['dropout_rate']
    )
    
    return model


if __name__ == '__main__':
    # 测试模型
    print("测试CNN-BiLSTM模型...")
    
    # 创建模型
    model = create_model()
    model.eval()
    
    # 打印模型信息
    info = model.get_model_info()
    print("\n模型信息:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # 测试前向传播
    batch_size = 4
    test_input = torch.randn(batch_size, 1, config.INPUT_DIM)
    
    with torch.no_grad():
        output = model(test_input)
    
    print(f"\n前向传播测试:")
    print(f"  输入形状: {test_input.shape}")
    print(f"  输出形状: {output.shape}")
    print(f"  输出示例: {output[:3, 0].numpy()}")
    
    print("\n模型结构:")
    print(model)

