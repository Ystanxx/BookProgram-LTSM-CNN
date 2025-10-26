"""
NIR光谱数据生成器
生成用于训练和测试的模拟NIR光谱数据
"""
import numpy as np
import os
import sys

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class NIRDataGenerator:
    """NIR光谱数据生成器"""
    
    def __init__(self, num_samples=700, random_seed=42):
        """
        初始化数据生成器
        
        Args:
            num_samples: 生成的样本数量
            random_seed: 随机种子
        """
        self.num_samples = num_samples
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        # 从配置文件获取参数
        self.input_dim = config.INPUT_DIM
        self.wavelength_range = config.WAVELENGTH_RANGE
        self.glucose_min = config.GLUCOSE_MIN
        self.glucose_max = config.GLUCOSE_MAX
        self.noise_level = config.DATA_CONFIG['noise_level']
        self.peak_positions = config.DATA_CONFIG['peak_positions']
        
        # 生成波长数组
        self.wavelengths = np.linspace(
            self.wavelength_range[0],
            self.wavelength_range[1],
            self.input_dim
        )
    
    def _generate_baseline(self):
        """生成基线吸光度"""
        x = np.linspace(0, 1, self.input_dim)
        # 使用多项式生成平滑的基线
        baseline = 0.3 + 0.1 * x - 0.05 * x**2 + 0.02 * np.sin(5 * np.pi * x)
        return baseline
    
    def _generate_peak(self, position, intensity, width=30):
        """
        生成高斯吸收峰
        
        Args:
            position: 峰位置（波长索引）
            intensity: 峰强度
            width: 峰宽度
        
        Returns:
            peak: 吸收峰数组
        """
        x = np.arange(self.input_dim)
        peak = intensity * np.exp(-((x - position) ** 2) / (2 * width ** 2))
        return peak
    
    def generate_spectrum(self, glucose_concentration):
        """
        生成单个NIR光谱
        
        Args:
            glucose_concentration: 葡萄糖浓度 (mg/dL)
        
        Returns:
            spectrum: 生成的NIR光谱
        """
        # 初始化谱图为基线
        spectrum = self._generate_baseline()
        
        # 葡萄糖浓度影响吸收峰强度
        # 浓度越高，吸收峰越强
        concentration_factor = glucose_concentration / self.glucose_max
        
        # 添加葡萄糖特征峰
        # NIR光谱中葡萄糖在多个波长处有特征吸收
        for i, pos in enumerate(self.peak_positions):
            # 不同位置的峰对浓度的响应不同
            response_factor = 0.8 + 0.4 * (i / len(self.peak_positions))
            peak_intensity = concentration_factor * response_factor * np.random.uniform(0.15, 0.25)
            width = np.random.uniform(25, 35)
            spectrum += self._generate_peak(pos, peak_intensity, width)
        
        # 添加一些次要峰（模拟水、其他成分的吸收）
        num_minor_peaks = np.random.randint(3, 6)
        for _ in range(num_minor_peaks):
            pos = np.random.randint(50, self.input_dim - 50)
            intensity = np.random.uniform(0.02, 0.08)
            width = np.random.uniform(20, 40)
            spectrum += self._generate_peak(pos, intensity, width)
        
        # 添加噪声
        noise = np.random.normal(0, self.noise_level, self.input_dim)
        spectrum += noise
        
        # 确保光谱值为正
        spectrum = np.maximum(spectrum, 0)
        
        # 归一化到合理范围
        spec_min = spectrum.min()
        spec_max = spectrum.max()
        spec_range = spec_max - spec_min
        
        if spec_range > 1e-10:
            spectrum = (spectrum - spec_min) / spec_range
        else:
            spectrum = np.full_like(spectrum, 0.5)
        
        return spectrum
    
    def generate_dataset(self):
        """
        生成完整数据集
        
        Returns:
            spectra: NIR光谱数组 (num_samples, input_dim)
            concentrations: 葡萄糖浓度数组 (num_samples,)
        """
        spectra = []
        concentrations = []
        
        for i in range(self.num_samples):
            # 生成均匀分布的葡萄糖浓度
            # 添加一些随机性使分布更自然
            base_concentration = (i / self.num_samples) * (self.glucose_max - self.glucose_min) + self.glucose_min
            concentration = base_concentration + np.random.uniform(-20, 20)
            concentration = np.clip(concentration, self.glucose_min, self.glucose_max)
            
            # 生成对应的NIR光谱
            spectrum = self.generate_spectrum(concentration)
            
            spectra.append(spectrum)
            concentrations.append(concentration)
        
        spectra = np.array(spectra, dtype=np.float32)
        concentrations = np.array(concentrations, dtype=np.float32)
        
        # 打乱顺序
        indices = np.random.permutation(self.num_samples)
        spectra = spectra[indices]
        concentrations = concentrations[indices]
        
        return spectra, concentrations
    
    def save_dataset(self, save_dir):
        """
        生成并保存数据集
        
        Args:
            save_dir: 保存目录
        """
        print(f"正在生成 {self.num_samples} 个NIR光谱样本...")
        spectra, concentrations = self.generate_dataset()
        
        # 保存为numpy文件
        os.makedirs(save_dir, exist_ok=True)
        np.save(os.path.join(save_dir, 'spectra.npy'), spectra)
        np.save(os.path.join(save_dir, 'concentrations.npy'), concentrations)
        
        print(f"数据集已保存到 {save_dir}")
        print(f"光谱形状: {spectra.shape}")
        print(f"浓度形状: {concentrations.shape}")
        
        return spectra, concentrations


def load_or_generate_data(data_dir, num_samples=700, regenerate=False):
    """
    加载或生成数据集
    
    Args:
        data_dir: 数据目录
        num_samples: 样本数量
        regenerate: 是否重新生成数据
    
    Returns:
        spectra, concentrations
    """
    spectra_path = os.path.join(data_dir, 'spectra.npy')
    concentrations_path = os.path.join(data_dir, 'concentrations.npy')
    
    # 检查数据是否已存在
    if not regenerate and os.path.exists(spectra_path) and os.path.exists(concentrations_path):
        print("加载已有数据...")
        spectra = np.load(spectra_path)
        concentrations = np.load(concentrations_path)
        print(f"加载完成: {len(spectra)} 个样本")
    else:
        print("生成新数据...")
        generator = NIRDataGenerator(num_samples=num_samples)
        spectra, concentrations = generator.save_dataset(data_dir)
    
    return spectra, concentrations


if __name__ == '__main__':
    # 测试数据生成器
    generator = NIRDataGenerator(num_samples=100)
    spectra, concentrations = generator.generate_dataset()
    
    print(f"\n数据统计:")
    print(f"光谱形状: {spectra.shape}")
    print(f"光谱范围: [{spectra.min():.3f}, {spectra.max():.3f}]")
    print(f"浓度形状: {concentrations.shape}")
    print(f"浓度范围: [{concentrations.min():.2f}, {concentrations.max():.2f}] mg/dL")
    print(f"浓度均值: {concentrations.mean():.2f} mg/dL")
    print(f"浓度标准差: {concentrations.std():.2f} mg/dL")
    
    # 显示前5个样本的浓度
    print(f"\n前5个样本的葡萄糖浓度:")
    for i in range(5):
        print(f"  样本{i+1}: {concentrations[i]:.2f} mg/dL")

