"""
训练脚本
实现CNN-BiLSTM模型的十折交叉验证训练
"""
import os
import sys
import torch
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import json
import time

# 配置matplotlib
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 导入项目模块
import config
from models import create_model
from utils import NIRDataModule, RegressionMetrics, calculate_loss, evaluate_model


class EarlyStopping:
    """早停机制"""
    
    def __init__(self, patience=15, min_delta=0.0, mode='min'):
        """
        初始化早停
        
        Args:
            patience: 耐心值（多少个epoch没改善就停止）
            min_delta: 最小改善幅度
            mode: 'min'表示越小越好，'max'表示越大越好
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score):
        """
        检查是否应该早停
        
        Args:
            score: 当前分数（例如验证损失）
        
        Returns:
            is_best: 是否是最佳模型
        """
        if self.best_score is None:
            self.best_score = score
            return True
        
        if self.mode == 'min':
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)
        
        if improved:
            self.best_score = score
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False


def train_one_epoch(model, train_loader, optimizer, device, epoch):
    """
    训练一个epoch
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        optimizer: 优化器
        device: 设备
        epoch: 当前epoch
    
    Returns:
        avg_loss: 平均损失
        metrics: 训练指标
    """
    model.train()
    total_loss = 0.0
    metrics_calculator = RegressionMetrics()
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for batch_idx, (spectra, concentrations) in enumerate(pbar):
        spectra = spectra.to(device)
        concentrations = concentrations.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        predictions = model(spectra)
        
        # 计算损失
        loss = calculate_loss(predictions, concentrations, config.LOSS_FUNCTION)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 记录
        total_loss += loss.item()
        metrics_calculator.update(predictions, concentrations)
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
        })
    
    avg_loss = total_loss / len(train_loader)
    metrics = metrics_calculator.compute()
    
    return avg_loss, metrics


def validate(model, val_loader, device):
    """
    验证模型
    
    Args:
        model: 模型
        val_loader: 验证数据加载器
        device: 设备
    
    Returns:
        avg_loss: 平均损失
        metrics: 验证指标
    """
    return evaluate_model(model, val_loader, device)


def train_with_k_fold(k_folds=10, save_results=True):
    """
    使用K折交叉验证训练模型
    
    Args:
        k_folds: 折数
        save_results: 是否保存结果
    
    Returns:
        fold_results: 各折的结果
    """
    print("=" * 80)
    print("开始训练CNN-BiLSTM模型")
    print("=" * 80)
    print(f"\n配置信息:")
    print(f"  设备: {config.DEVICE}")
    print(f"  批次大小: {config.BATCH_SIZE}")
    print(f"  学习率: {config.LEARNING_RATE}")
    print(f"  训练轮数: {config.EPOCHS}")
    print(f"  交叉验证折数: {k_folds}")
    print(f"  早停耐心值: {config.EARLY_STOPPING_PATIENCE}")
    
    # 创建数据模块
    data_module = NIRDataModule(
        data_dir=config.DATA_DIR,
        batch_size=config.BATCH_SIZE,
        num_workers=0
    )
    
    # 存储所有折的结果
    fold_results = []
    all_train_losses = []
    all_val_losses = []
    
    # K折交叉验证
    for fold, train_loader, val_loader in data_module.get_k_fold_dataloaders(
        k_folds=k_folds, random_state=42
    ):
        print("\n" + "=" * 80)
        print(f"折 {fold + 1}/{k_folds}")
        print("=" * 80)
        
        # 创建模型
        model = create_model()
        model = model.to(config.DEVICE)
        
        # 打印模型信息（仅第一折）
        if fold == 0:
            model_info = model.get_model_info()
            print(f"\n模型信息:")
            print(f"  模型名称: {model_info['model_name']}")
            print(f"  总参数量: {model_info['total_parameters']:,}")
            print(f"  可训练参数: {model_info['trainable_parameters']:,}")
        
        # 优化器
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
        
        # 学习率调度器
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=config.LR_SCHEDULER['factor'],
            patience=config.LR_SCHEDULER['patience'],
            min_lr=config.LR_SCHEDULER['min_lr'],
            verbose=True
        )
        
        # 早停
        early_stopping = EarlyStopping(
            patience=config.EARLY_STOPPING_PATIENCE,
            mode='min'
        )
        
        # 训练历史
        train_losses = []
        val_losses = []
        val_metrics_history = []
        best_val_loss = float('inf')
        
        # 训练循环
        for epoch in range(1, config.EPOCHS + 1):
            # 训练
            train_loss, train_metrics = train_one_epoch(
                model, train_loader, optimizer, config.DEVICE, epoch
            )
            
            # 验证
            val_metrics, val_loss = validate(model, val_loader, config.DEVICE)
            
            # 记录
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            val_metrics_history.append(val_metrics)
            
            # 打印信息
            print(f"\nEpoch {epoch}/{config.EPOCHS}:")
            print(f"  训练损失: {train_loss:.4f}")
            print(f"  验证损失: {val_loss:.4f}")
            print(f"  验证R²:   {val_metrics['R2']:.4f}")
            print(f"  验证RMSE: {val_metrics['RMSE']:.4f}")
            
            # 学习率调度
            scheduler.step(val_loss)
            
            # 保存最佳模型
            is_best = early_stopping(val_loss)
            if is_best:
                best_val_loss = val_loss
                model_path = config.MODEL_SAVE_PATH.format(fold + 1)
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'val_metrics': val_metrics,
                }, model_path)
                print(f"  ✓ 保存最佳模型 (验证损失: {val_loss:.4f})")
            
            # 早停检查
            if early_stopping.early_stop:
                print(f"\n早停触发！在第 {epoch} 轮停止训练")
                break
        
        # 加载最佳模型并在验证集上评估
        print(f"\n加载折 {fold + 1} 的最佳模型进行最终评估...")
        model_path = config.MODEL_SAVE_PATH.format(fold + 1)
        checkpoint = torch.load(model_path, map_location=config.DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        final_metrics, final_loss = validate(model, val_loader, config.DEVICE)
        
        print(f"\n折 {fold + 1} 最终验证结果:")
        print(f"  MSE:  {final_metrics['MSE']:.4f}")
        print(f"  RMSE: {final_metrics['RMSE']:.4f}")
        print(f"  MAE:  {final_metrics['MAE']:.4f}")
        print(f"  R²:   {final_metrics['R2']:.4f}")
        print(f"  MAPE: {final_metrics['MAPE']:.2f}%")
        
        # 保存结果
        fold_result = {
            'fold': fold + 1,
            'best_epoch': checkpoint['epoch'],
            'train_losses': train_losses,
            'val_losses': val_losses,
            'final_metrics': final_metrics,
            'final_loss': final_loss
        }
        fold_results.append(fold_result)
        all_train_losses.append(train_losses)
        all_val_losses.append(val_losses)
    
    # 汇总所有折的结果
    print("\n" + "=" * 80)
    print("十折交叉验证完成！")
    print("=" * 80)
    
    # 计算平均指标
    avg_metrics = {
        'MSE': np.mean([r['final_metrics']['MSE'] for r in fold_results]),
        'RMSE': np.mean([r['final_metrics']['RMSE'] for r in fold_results]),
        'MAE': np.mean([r['final_metrics']['MAE'] for r in fold_results]),
        'R2': np.mean([r['final_metrics']['R2'] for r in fold_results]),
        'MAPE': np.mean([r['final_metrics']['MAPE'] for r in fold_results]),
    }
    
    std_metrics = {
        'MSE': np.std([r['final_metrics']['MSE'] for r in fold_results]),
        'RMSE': np.std([r['final_metrics']['RMSE'] for r in fold_results]),
        'MAE': np.std([r['final_metrics']['MAE'] for r in fold_results]),
        'R2': np.std([r['final_metrics']['R2'] for r in fold_results]),
        'MAPE': np.std([r['final_metrics']['MAPE'] for r in fold_results]),
    }
    
    print(f"\n平均验证指标 (均值 ± 标准差):")
    print(f"  MSE:  {avg_metrics['MSE']:.4f} ± {std_metrics['MSE']:.4f}")
    print(f"  RMSE: {avg_metrics['RMSE']:.4f} ± {std_metrics['RMSE']:.4f}")
    print(f"  MAE:  {avg_metrics['MAE']:.4f} ± {std_metrics['MAE']:.4f}")
    print(f"  R²:   {avg_metrics['R2']:.4f} ± {std_metrics['R2']:.4f}")
    print(f"  MAPE: {avg_metrics['MAPE']:.2f}% ± {std_metrics['MAPE']:.2f}%")
    
    # 保存结果
    if save_results:
        # 保存详细结果
        results = {
            'config': {
                'k_folds': k_folds,
                'batch_size': config.BATCH_SIZE,
                'learning_rate': config.LEARNING_RATE,
                'epochs': config.EPOCHS,
                'model_config': config.MODEL_CONFIG,
            },
            'fold_results': fold_results,
            'average_metrics': avg_metrics,
            'std_metrics': std_metrics,
        }
        
        results_path = os.path.join(config.RESULT_DIR, 'training_results.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=4, ensure_ascii=False)
        print(f"\n结果已保存到: {results_path}")
        
        # 绘制训练曲线
        plot_training_curves(all_train_losses, all_val_losses, k_folds)
    
    return fold_results


def plot_training_curves(all_train_losses, all_val_losses, k_folds):
    """
    绘制训练曲线
    
    Args:
        all_train_losses: 所有折的训练损失
        all_val_losses: 所有折的验证损失
        k_folds: 折数
    """
    plt.figure(figsize=(15, 5))
    
    # 子图1: 每一折的训练和验证损失
    plt.subplot(1, 2, 1)
    for fold in range(k_folds):
        epochs = range(1, len(all_train_losses[fold]) + 1)
        plt.plot(epochs, all_train_losses[fold], alpha=0.3, color='blue')
        plt.plot(epochs, all_val_losses[fold], alpha=0.3, color='red')
    
    # 绘制平均曲线
    max_len = max(len(losses) for losses in all_train_losses)
    avg_train = []
    avg_val = []
    for i in range(max_len):
        train_at_epoch = [losses[i] for losses in all_train_losses if i < len(losses)]
        val_at_epoch = [losses[i] for losses in all_val_losses if i < len(losses)]
        avg_train.append(np.mean(train_at_epoch))
        avg_val.append(np.mean(val_at_epoch))
    
    epochs = range(1, max_len + 1)
    plt.plot(epochs, avg_train, linewidth=2, color='blue', label='平均训练损失')
    plt.plot(epochs, avg_val, linewidth=2, color='red', label='平均验证损失')
    
    plt.xlabel('Epoch')
    plt.ylabel('损失 (MSE)')
    plt.title(f'{k_folds}折交叉验证训练曲线')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2: 最终性能分布
    plt.subplot(1, 2, 2)
    final_train_losses = [losses[-1] for losses in all_train_losses]
    final_val_losses = [losses[-1] for losses in all_val_losses]
    
    x = np.arange(k_folds) + 1
    width = 0.35
    plt.bar(x - width/2, final_train_losses, width, label='训练损失', alpha=0.8)
    plt.bar(x + width/2, final_val_losses, width, label='验证损失', alpha=0.8)
    
    plt.xlabel('折')
    plt.ylabel('最终损失 (MSE)')
    plt.title('各折最终性能')
    plt.xticks(x)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    # 保存图片
    plot_path = os.path.join(config.RESULT_DIR, 'training_curves.png')
    plt.savefig(plot_path, dpi=config.PLOT_CONFIG['dpi'], bbox_inches='tight')
    print(f"训练曲线已保存到: {plot_path}")
    plt.close()


if __name__ == '__main__':
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 开始训练
    start_time = time.time()
    fold_results = train_with_k_fold(k_folds=config.K_FOLDS, save_results=True)
    end_time = time.time()
    
    print(f"\n总训练时间: {(end_time - start_time) / 60:.2f} 分钟")
    print("\n训练完成！")

