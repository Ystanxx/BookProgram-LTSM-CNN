"""
快速开始脚本
演示数据生成、模型创建和前向传播
"""
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 导入项目模块
import config
from models import create_model
from data import NIRDataGenerator


def demo_data_generation():
    """演示数据生成"""
    print("=" * 80)
    print("1. 数据生成演示")
    print("=" * 80)
    
    # 创建数据生成器
    generator = NIRDataGenerator(num_samples=20)
    
    # 生成数据
    spectra, concentrations = generator.generate_dataset()
    
    print(f"\n生成的数据:")
    print(f"  光谱形状: {spectra.shape}")
    print(f"  浓度形状: {concentrations.shape}")
    print(f"  光谱范围: [{spectra.min():.3f}, {spectra.max():.3f}]")
    print(f"  浓度范围: [{concentrations.min():.2f}, {concentrations.max():.2f}] mg/dL")
    
    # 可视化几个样本
    print(f"\n可视化5个不同浓度的光谱样本...")
    
    # 选择5个不同浓度的样本
    sorted_indices = np.argsort(concentrations)
    selected_indices = [
        sorted_indices[0],           # 最低浓度
        sorted_indices[len(sorted_indices)//4],
        sorted_indices[len(sorted_indices)//2],
        sorted_indices[3*len(sorted_indices)//4],
        sorted_indices[-1]           # 最高浓度
    ]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    
    for i, idx in enumerate(selected_indices):
        ax = axes[i]
        spectrum = spectra[idx]
        concentration = concentrations[idx]
        
        ax.plot(generator.wavelengths, spectrum, linewidth=1.5)
        ax.set_xlabel('波长 (nm)')
        ax.set_ylabel('吸光度 (归一化)')
        ax.set_title(f'样本 {i+1}: 葡萄糖浓度 {concentration:.1f} mg/dL')
        ax.grid(True, alpha=0.3)
    
    # 删除多余的子图
    fig.delaxes(axes[5])
    
    plt.tight_layout()
    save_path = 'results/sample_spectra.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"光谱图已保存到: {save_path}")
    plt.close()
    
    return spectra, concentrations


def demo_model_creation():
    """演示模型创建"""
    print("\n" + "=" * 80)
    print("2. 模型创建演示")
    print("=" * 80)
    
    # 创建模型
    model = create_model()
    
    # 打印模型信息
    model_info = model.get_model_info()
    print(f"\n模型信息:")
    print(f"  模型名称: {model_info['model_name']}")
    print(f"  输入维度: {model_info['input_dim']}")
    print(f"  CNN输出通道: {model_info['cnn_out_channels']}")
    print(f"  CNN输出长度: {model_info['cnn_out_length']}")
    print(f"  LSTM隐藏维度: {model_info['lstm_hidden_dim']}")
    print(f"  LSTM层数: {model_info['lstm_num_layers']}")
    print(f"  是否双向: {model_info['bidirectional']}")
    print(f"  总参数量: {model_info['total_parameters']:,}")
    print(f"  可训练参数: {model_info['trainable_parameters']:,}")
    
    # 打印模型结构（简化版）
    print(f"\n模型结构概览:")
    print(model)
    
    return model


def demo_forward_pass(model, spectra):
    """演示前向传播"""
    print("\n" + "=" * 80)
    print("3. 前向传播演示")
    print("=" * 80)
    
    # 将模型设置为评估模式
    model.eval()
    model = model.to(config.DEVICE)
    
    # 选择一个batch的数据
    batch_size = 4
    batch_spectra = spectra[:batch_size]
    
    # 转换为tensor并添加通道维度
    batch_tensor = torch.FloatTensor(batch_spectra).unsqueeze(1)  # (batch_size, 1, input_dim)
    batch_tensor = batch_tensor.to(config.DEVICE)
    
    print(f"\n输入张量形状: {batch_tensor.shape}")
    
    # 前向传播
    with torch.no_grad():
        output = model(batch_tensor)
    
    print(f"输出张量形状: {output.shape}")
    print(f"\n预测的葡萄糖浓度:")
    for i, conc in enumerate(output.cpu().numpy()):
        print(f"  样本 {i+1}: {conc[0]:.2f} mg/dL")
    
    print(f"\n前向传播成功！")


def demo_training_loop():
    """演示简单的训练循环"""
    print("\n" + "=" * 80)
    print("4. 训练循环演示 (3个epoch)")
    print("=" * 80)
    
    # 生成小量数据
    generator = NIRDataGenerator(num_samples=50)
    spectra, concentrations = generator.generate_dataset()
    
    # 创建模型
    model = create_model()
    model = model.to(config.DEVICE)
    
    # 准备数据
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    spectra_norm = scaler.fit_transform(spectra)
    
    # 转换为tensor
    X = torch.FloatTensor(spectra_norm).unsqueeze(1).to(config.DEVICE)
    y = torch.FloatTensor(concentrations).to(config.DEVICE)
    
    # 定义优化器和损失函数
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()
    
    # 训练几个epoch
    model.train()
    losses = []
    
    for epoch in range(1, 4):
        optimizer.zero_grad()
        
        # 前向传播
        predictions = model(X).squeeze()
        
        # 计算损失
        loss = criterion(predictions, y)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        print(f"Epoch {epoch}/3 - Loss: {loss.item():.4f}")
    
    print(f"\n训练完成！损失从 {losses[0]:.4f} 降到 {losses[-1]:.4f}")
    
    # 评估
    model.eval()
    with torch.no_grad():
        predictions = model(X).squeeze()
        final_loss = criterion(predictions, y)
        
        # 计算R²
        y_np = y.cpu().numpy()
        pred_np = predictions.cpu().numpy()
        ss_res = np.sum((y_np - pred_np) ** 2)
        ss_tot = np.sum((y_np - y_np.mean()) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        print(f"\n最终评估:")
        print(f"  MSE: {final_loss.item():.4f}")
        print(f"  R²:  {r2:.4f}")


def main():
    """主函数"""
    print("欢迎使用CNN-BiLSTM NIR光谱葡萄糖浓度预测系统")
    print(f"使用设备: {config.DEVICE}\n")
    
    # 1. 数据生成演示
    spectra, concentrations = demo_data_generation()
    
    # 2. 模型创建演示
    model = demo_model_creation()
    
    # 3. 前向传播演示
    demo_forward_pass(model, spectra)
    
    # 4. 简单训练循环演示
    demo_training_loop()
    
    print("\n" + "=" * 80)
    print("快速开始演示完成！")
    print("=" * 80)
    print("\n下一步:")
    print("  1. 运行 'python train.py' 开始完整的十折交叉验证训练")
    print("  2. 运行 'python predict.py --mode ensemble' 使用训练好的模型进行预测")
    print("\n详细说明请参考 使用指南.md")


if __name__ == '__main__':
    main()

