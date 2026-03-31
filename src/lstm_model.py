"""
LSTM 模型模块
使用长短期记忆网络预测股票价格
"""

import os
import random
import numpy as np

# 随机种子
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# 必须在导入 TensorFlow 之前设置
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTHONHASHSEED'] = str(SEED)

import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import LSTM, Dense, Dropout # type: ignore
from tensorflow.keras.callbacks import EarlyStopping # type: ignore
import warnings
warnings.filterwarnings("ignore")

# TensorFlow 随机种子
try:
    import tensorflow as tf
    tf.random.set_seed(SEED)
except ImportError:
    pass


class LSTMModel:
    """LSTM 股票价格预测模型"""

    def __init__(self, lookback: int = 60, units: int = 50,
                 dropout: float = 0.2, epochs: int = 50, seed: int = 42):
        """
        初始化 LSTM 模型

        Args:
            lookback: 回溯时间步长（用过去多少天的数据预测）
            units: LSTM 单元数量
            dropout: Dropout 比例
            epochs: 训练轮数
            seed: 随机种子
        """
        self.lookback = lookback
        self.units = units
        self.dropout = dropout
        self.epochs = epochs
        self.seed = seed
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.history = None
        
        # 设置随机种子
        np.random.seed(self.seed)
        try:
            import tensorflow as tf
            tf.random.set_seed(self.seed)
        except ImportError:
            pass
    
    def _create_sequences(self, data: np.ndarray) -> tuple:
        """
        创建序列数据
        
        Args:
            data: 一维价格数据
            
        Returns:
            (X, y) 训练数据
        """
        X, y = [], []
        for i in range(self.lookback, len(data)):
            X.append(data[i-self.lookback:i, 0])
            y.append(data[i, 0])
        return np.array(X), np.array(y)
    
    def fit(self, data: pd.Series, validation_split: float = 0.2):
        """
        训练模型
        
        Args:
            data: 时间序列数据
            validation_split: 验证集比例
        """
        print("正在预处理数据...")
        # 数据归一化
        prices = data.values.reshape(-1, 1) # type: ignore
        scaled_prices = self.scaler.fit_transform(prices)
        
        # 创建序列
        X, y = self._create_sequences(scaled_prices)
        
        # 重塑输入为 (samples, timesteps, features)
        X = X.reshape((X.shape[0], X.shape[1], 1))
        
        # 划分训练集和验证集
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        print(f"训练集大小：{len(X_train)}, 验证集大小：{len(X_val)}")
        print("正在构建 LSTM 模型...")
        
        # 构建模型
        self.model = Sequential([
            LSTM(self.units, activation='relu', 
                 input_shape=(self.lookback, 1), return_sequences=True),
            Dropout(self.dropout),
            LSTM(self.units, activation='relu'),
            Dropout(self.dropout),
            Dense(25, activation='relu'),
            Dense(1)
        ])
        
        self.model.compile(optimizer='adam', loss='mse')
        
        # 早停机制
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=0
        )
        
        print("正在训练模型...")
        self.history = self.model.fit(
            X_train, y_train,
            epochs=self.epochs,
            batch_size=32,
            validation_data=(X_val, y_val),
            callbacks=[early_stop],
            verbose=1
        )
        
        print("模型训练完成")
    
    def predict(self, data: pd.Series, steps: int = 7) -> np.ndarray:
        """
        预测未来价格
        
        Args:
            data: 历史价格数据
            steps: 预测步数
            
        Returns:
            预测值数组
        """
        if self.model is None:
            raise ValueError("模型尚未训练，请先调用 fit() 方法")
        
        # 获取最后 lookback 个数据点作为初始输入
        last_prices = data.values[-self.lookback:].reshape(-1, 1) # type: ignore
        last_scaled = self.scaler.transform(last_prices)
        
        predictions = []
        current_input = last_scaled.reshape((1, self.lookback, 1))
        
        for _ in range(steps):
            # 预测下一步
            pred_scaled = self.model.predict(current_input, verbose=0)[0, 0]
            predictions.append(pred_scaled)
            
            # 更新输入：移除第一个元素，添加新预测值
            current_input = np.roll(current_input, -1, axis=1)
            current_input[0, -1, 0] = pred_scaled
        
        # 反归一化
        predictions = np.array(predictions).reshape(-1, 1)
        predictions = self.scaler.inverse_transform(predictions)
        
        return predictions.flatten()
    
    def get_training_history(self) -> dict:
        """获取训练历史记录"""
        if self.history is None:
            return {}
        return self.history.history


if __name__ == "__main__":
    # 测试代码
    from data_loader import StockDataLoader
    
    loader = StockDataLoader()
    prices = loader.get_close_prices("AAPL", "2023-01-01", "2024-12-31")
    
    model = LSTMModel(lookback=60, units=50, epochs=30)
    model.fit(prices)
    
    forecast = model.predict(prices, steps=7)
    print(f"\n未来 7 天预测价格：")
    for i, price in enumerate(forecast, 1):
        print(f"第{i}天：${price:.2f}")
