"""
预测脚本
使用训练好的CNN-BiLSTM模型进行葡萄糖浓度预测
"""
import os
import sys
import torch
import numpy as np
from sklearn.preprocessing import StandardScaler

# 导入项目模块
import config
from models import create_model
from data import load_or_generate_data


class GlucosePredictor:
    """葡萄糖浓度预测器"""
    
    def __init__(self, model_path, device=None):
        """
        初始化预测器
        
        Args:
            model_path: 模型路径
            device: 设备（None则使用配置中的设备）
        """
        self.device = device if device is not None else config.DEVICE
        self.model = None
        self.scaler = StandardScaler()
        self.model_path = model_path
        
        # 加载模型
        self.load_model()
    
    def load_model(self):
        """加载训练好的模型"""
        print(f"正在加载模型: {self.model_path}")
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        
        # 创建模型
        self.model = create_model()
        self.model = self.model.to(self.device)
        
        # 加载权重
        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"模型加载成功！")
        if 'val_metrics' in checkpoint:
            print(f"  验证R²: {checkpoint['val_metrics']['R2']:.4f}")
            print(f"  验证RMSE: {checkpoint['val_metrics']['RMSE']:.4f}")
    
    def fit_scaler(self, spectra):
        """
        在数据上拟合标准化器
        
        Args:
            spectra: 光谱数据 (N, input_dim)
        """
        self.scaler.fit(spectra)
        print("标准化器已拟合")
    
    def predict(self, spectrum):
        """
        预测单个样本的葡萄糖浓度
        
        Args:
            spectrum: 单个光谱 (input_dim,) 或 (1, input_dim)
        
        Returns:
            concentration: 预测的葡萄糖浓度
        """
        # 确保维度正确
        if spectrum.ndim == 1:
            spectrum = spectrum.reshape(1, -1)
        
        # 标准化
        spectrum_norm = self.scaler.transform(spectrum)
        
        # 转换为tensor并添加通道维度
        spectrum_tensor = torch.FloatTensor(spectrum_norm).unsqueeze(1)  # (1, 1, input_dim)
        spectrum_tensor = spectrum_tensor.to(self.device)
        
        # 预测
        with torch.no_grad():
            output = self.model(spectrum_tensor)
            concentration = output.item()
        
        return concentration
    
    def predict_batch(self, spectra):
        """
        批量预测葡萄糖浓度
        
        Args:
            spectra: 光谱数据 (N, input_dim)
        
        Returns:
            concentrations: 预测的葡萄糖浓度数组 (N,)
        """
        # 标准化
        spectra_norm = self.scaler.transform(spectra)
        
        # 转换为tensor并添加通道维度
        spectra_tensor = torch.FloatTensor(spectra_norm).unsqueeze(1)  # (N, 1, input_dim)
        spectra_tensor = spectra_tensor.to(self.device)
        
        # 预测
        with torch.no_grad():
            outputs = self.model(spectra_tensor)
            concentrations = outputs.squeeze().cpu().numpy()
        
        return concentrations


class EnsemblePredictor:
    """集成预测器（使用多个折的模型）"""
    
    def __init__(self, k_folds=10, device=None):
        """
        初始化集成预测器
        
        Args:
            k_folds: 折数
            device: 设备
        """
        self.k_folds = k_folds
        self.device = device if device is not None else config.DEVICE
        self.predictors = []
        
        # 加载所有折的模型
        self.load_all_models()
    
    def load_all_models(self):
        """加载所有折的模型"""
        print(f"正在加载 {self.k_folds} 个模型...")
        
        for fold in range(1, self.k_folds + 1):
            model_path = config.MODEL_SAVE_PATH.format(fold)
            if os.path.exists(model_path):
                predictor = GlucosePredictor(model_path, self.device)
                self.predictors.append(predictor)
            else:
                print(f"⚠️  警告: 模型 {model_path} 不存在，跳过")
        
        print(f"成功加载 {len(self.predictors)} 个模型")
    
    def fit_scaler(self, spectra):
        """
        在数据上拟合所有预测器的标准化器
        
        Args:
            spectra: 光谱数据 (N, input_dim)
        """
        for predictor in self.predictors:
            predictor.fit_scaler(spectra)
        print("所有标准化器已拟合")
    
    def predict(self, spectrum):
        """
        集成预测单个样本
        
        Args:
            spectrum: 单个光谱 (input_dim,)
        
        Returns:
            mean_concentration: 平均预测浓度
            std_concentration: 预测标准差
        """
        concentrations = []
        
        for predictor in self.predictors:
            conc = predictor.predict(spectrum)
            concentrations.append(conc)
        
        concentrations = np.array(concentrations)
        mean_conc = np.mean(concentrations)
        std_conc = np.std(concentrations)
        
        return mean_conc, std_conc
    
    def predict_batch(self, spectra):
        """
        集成批量预测
        
        Args:
            spectra: 光谱数据 (N, input_dim)
        
        Returns:
            mean_concentrations: 平均预测浓度 (N,)
            std_concentrations: 预测标准差 (N,)
        """
        all_predictions = []
        
        for predictor in self.predictors:
            concs = predictor.predict_batch(spectra)
            all_predictions.append(concs)
        
        all_predictions = np.array(all_predictions)  # (k_folds, N)
        mean_concs = np.mean(all_predictions, axis=0)
        std_concs = np.std(all_predictions, axis=0)
        
        return mean_concs, std_concs


def demo_single_model_prediction():
    """单模型预测示例"""
    print("=" * 80)
    print("单模型预测示例")
    print("=" * 80)
    
    # 加载数据
    spectra, concentrations = load_or_generate_data(config.DATA_DIR)
    
    # 使用第一折的模型
    model_path = config.MODEL_SAVE_PATH.format(1)
    predictor = GlucosePredictor(model_path)
    
    # 在所有数据上拟合scaler（实际应用中应该只用训练数据）
    predictor.fit_scaler(spectra)
    
    # 选择一些测试样本
    test_indices = np.random.choice(len(spectra), 5, replace=False)
    
    print(f"\n预测结果:")
    print("-" * 60)
    for i, idx in enumerate(test_indices, 1):
        spectrum = spectra[idx]
        true_conc = concentrations[idx]
        pred_conc = predictor.predict(spectrum)
        error = abs(pred_conc - true_conc)
        error_pct = (error / true_conc) * 100 if true_conc != 0 else 0
        
        print(f"样本 {i}:")
        print(f"  真实浓度: {true_conc:.2f} mg/dL")
        print(f"  预测浓度: {pred_conc:.2f} mg/dL")
        print(f"  绝对误差: {error:.2f} mg/dL ({error_pct:.2f}%)")
        print()


def demo_ensemble_prediction():
    """集成预测示例"""
    print("=" * 80)
    print("集成预测示例 (使用所有折的模型)")
    print("=" * 80)
    
    # 加载数据
    spectra, concentrations = load_or_generate_data(config.DATA_DIR)
    
    # 创建集成预测器
    ensemble = EnsemblePredictor(k_folds=config.K_FOLDS)
    
    # 在所有数据上拟合scaler
    ensemble.fit_scaler(spectra)
    
    # 选择一些测试样本
    test_indices = np.random.choice(len(spectra), 5, replace=False)
    
    print(f"\n集成预测结果:")
    print("-" * 60)
    for i, idx in enumerate(test_indices, 1):
        spectrum = spectra[idx]
        true_conc = concentrations[idx]
        pred_conc, std_conc = ensemble.predict(spectrum)
        error = abs(pred_conc - true_conc)
        error_pct = (error / true_conc) * 100 if true_conc != 0 else 0
        
        print(f"样本 {i}:")
        print(f"  真实浓度: {true_conc:.2f} mg/dL")
        print(f"  预测浓度: {pred_conc:.2f} ± {std_conc:.2f} mg/dL")
        print(f"  绝对误差: {error:.2f} mg/dL ({error_pct:.2f}%)")
        print()


def demo_batch_prediction():
    """批量预测示例"""
    print("=" * 80)
    print("批量预测示例")
    print("=" * 80)
    
    # 加载数据
    spectra, concentrations = load_or_generate_data(config.DATA_DIR)
    
    # 创建集成预测器
    ensemble = EnsemblePredictor(k_folds=config.K_FOLDS)
    ensemble.fit_scaler(spectra)
    
    # 随机选择100个样本进行批量预测
    test_indices = np.random.choice(len(spectra), 100, replace=False)
    test_spectra = spectra[test_indices]
    test_concentrations = concentrations[test_indices]
    
    print(f"\n对 {len(test_spectra)} 个样本进行批量预测...")
    pred_concentrations, std_concentrations = ensemble.predict_batch(test_spectra)
    
    # 计算评估指标
    from utils.metrics import RegressionMetrics
    metrics_calc = RegressionMetrics()
    metrics_calc.update(pred_concentrations, test_concentrations)
    metrics = metrics_calc.compute()
    
    print(f"\n批量预测性能:")
    print(f"  MSE:  {metrics['MSE']:.4f}")
    print(f"  RMSE: {metrics['RMSE']:.4f}")
    print(f"  MAE:  {metrics['MAE']:.4f}")
    print(f"  R²:   {metrics['R2']:.4f}")
    print(f"  MAPE: {metrics['MAPE']:.2f}%")
    
    # 显示几个样本的详细结果
    print(f"\n前5个样本的详细预测:")
    print("-" * 60)
    for i in range(5):
        true_conc = test_concentrations[i]
        pred_conc = pred_concentrations[i]
        std_conc = std_concentrations[i]
        error = abs(pred_conc - true_conc)
        
        print(f"样本 {i+1}:")
        print(f"  真实: {true_conc:.2f} mg/dL")
        print(f"  预测: {pred_conc:.2f} ± {std_conc:.2f} mg/dL")
        print(f"  误差: {error:.2f} mg/dL")
        print()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='葡萄糖浓度预测')
    parser.add_argument('--mode', type=str, default='ensemble',
                        choices=['single', 'ensemble', 'batch'],
                        help='预测模式')
    
    args = parser.parse_args()
    
    # 设置随机种子
    np.random.seed(42)
    
    if args.mode == 'single':
        demo_single_model_prediction()
    elif args.mode == 'ensemble':
        demo_ensemble_prediction()
    elif args.mode == 'batch':
        demo_batch_prediction()

