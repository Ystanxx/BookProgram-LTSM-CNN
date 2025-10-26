"""
评估指标
包含回归任务的评估指标计算
"""
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os
import sys

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def calculate_loss(predictions, targets, loss_type='MSE'):
    """
    计算损失
    
    Args:
        predictions: 预测值 (batch_size, 1) 或 (batch_size,)
        targets: 真实值 (batch_size,)
        loss_type: 损失函数类型
    
    Returns:
        loss: 损失值
    """
    # 确保维度一致
    if predictions.dim() == 2 and predictions.size(1) == 1:
        predictions = predictions.squeeze(1)
    
    if loss_type == 'MSE':
        criterion = nn.MSELoss()
    elif loss_type == 'MAE':
        criterion = nn.L1Loss()
    elif loss_type == 'SmoothL1':
        criterion = nn.SmoothL1Loss()
    else:
        raise ValueError(f"不支持的损失函数类型: {loss_type}")
    
    loss = criterion(predictions, targets)
    return loss


class RegressionMetrics:
    """回归评估指标计算器"""
    
    def __init__(self):
        """初始化指标计算器"""
        self.reset()
    
    def reset(self):
        """重置所有累积的预测和标签"""
        self.predictions = []
        self.targets = []
    
    def update(self, predictions, targets):
        """
        更新指标
        
        Args:
            predictions: 预测值，可以是Tensor或ndarray
            targets: 真实值，可以是Tensor或ndarray
        """
        # 转换为numpy数组
        if torch.is_tensor(predictions):
            predictions = predictions.detach().cpu().numpy()
        if torch.is_tensor(targets):
            targets = targets.detach().cpu().numpy()
        
        # 确保是一维数组
        predictions = predictions.flatten()
        targets = targets.flatten()
        
        self.predictions.extend(predictions)
        self.targets.extend(targets)
    
    def compute(self):
        """
        计算所有指标
        
        Returns:
            metrics: 包含所有指标的字典
        """
        if len(self.predictions) == 0:
            return {
                'MSE': 0.0,
                'RMSE': 0.0,
                'MAE': 0.0,
                'R2': 0.0,
                'MAPE': 0.0
            }
        
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        
        # 均方误差
        mse = mean_squared_error(targets, predictions)
        
        # 均方根误差
        rmse = np.sqrt(mse)
        
        # 平均绝对误差
        mae = mean_absolute_error(targets, predictions)
        
        # R²分数
        r2 = r2_score(targets, predictions)
        
        # 平均绝对百分比误差
        # 避免除以零
        mask = targets != 0
        if mask.sum() > 0:
            mape = np.mean(np.abs((targets[mask] - predictions[mask]) / targets[mask])) * 100
        else:
            mape = 0.0
        
        metrics = {
            'MSE': float(mse),
            'RMSE': float(rmse),
            'MAE': float(mae),
            'R2': float(r2),
            'MAPE': float(mape)
        }
        
        return metrics
    
    def compute_and_reset(self):
        """计算指标并重置"""
        metrics = self.compute()
        self.reset()
        return metrics
    
    def print_metrics(self, metrics, prefix=''):
        """
        打印指标
        
        Args:
            metrics: 指标字典
            prefix: 打印前缀
        """
        print(f"{prefix}MSE:  {metrics['MSE']:.4f}")
        print(f"{prefix}RMSE: {metrics['RMSE']:.4f}")
        print(f"{prefix}MAE:  {metrics['MAE']:.4f}")
        print(f"{prefix}R²:   {metrics['R2']:.4f}")
        print(f"{prefix}MAPE: {metrics['MAPE']:.2f}%")


def evaluate_model(model, dataloader, device):
    """
    评估模型性能
    
    Args:
        model: 模型
        dataloader: 数据加载器
        device: 设备
    
    Returns:
        metrics: 评估指标字典
        loss: 平均损失
    """
    model.eval()
    metrics_calculator = RegressionMetrics()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for spectra, concentrations in dataloader:
            spectra = spectra.to(device)
            concentrations = concentrations.to(device)
            
            # 前向传播
            predictions = model(spectra)
            
            # 计算损失
            loss = calculate_loss(predictions, concentrations, config.LOSS_FUNCTION)
            total_loss += loss.item()
            num_batches += 1
            
            # 更新指标
            metrics_calculator.update(predictions, concentrations)
    
    # 计算平均损失
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    # 计算指标
    metrics = metrics_calculator.compute()
    
    return metrics, avg_loss


if __name__ == '__main__':
    # 测试指标计算
    print("测试回归指标计算...")
    
    # 创建模拟数据
    np.random.seed(42)
    true_values = np.random.uniform(0, 500, 100)
    predictions = true_values + np.random.normal(0, 20, 100)  # 添加噪声
    
    # 计算指标
    metrics_calc = RegressionMetrics()
    metrics_calc.update(predictions, true_values)
    metrics = metrics_calc.compute()
    
    print("\n指标结果:")
    metrics_calc.print_metrics(metrics, prefix="  ")
    
    # 测试Tensor输入
    print("\n\n测试Tensor输入...")
    tensor_preds = torch.FloatTensor(predictions)
    tensor_targets = torch.FloatTensor(true_values)
    
    metrics_calc.reset()
    metrics_calc.update(tensor_preds, tensor_targets)
    metrics2 = metrics_calc.compute()
    
    print("指标结果:")
    metrics_calc.print_metrics(metrics2, prefix="  ")

