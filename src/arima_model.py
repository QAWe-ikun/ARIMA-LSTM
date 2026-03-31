"""
ARIMA 模型模块
使用 ARIMA 模型预测股票价格
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import pmdarima as pm
import warnings
warnings.filterwarnings("ignore")


class ARIMAModel:
    """ARIMA 股票价格预测模型"""
    
    def __init__(self, auto_order: bool = True, order: tuple = (5, 1, 0)):
        """
        初始化 ARIMA 模型
        
        Args:
            auto_order: 是否自动选择最优参数
            order: ARIMA 参数 (p, d, q)，当 auto_order=False 时使用
        """
        self.auto_order = auto_order
        self.order = order
        self.model = None
        self.results = None
        self.best_order = None
    
    def fit(self, data: pd.Series):
        """
        训练模型

        Args:
            data: 时间序列数据
        """
        if self.auto_order:
            print("正在自动选择最优 ARIMA 参数...")
            # 使用 auto_arima 自动选择参数，扩大搜索范围
            self.model = pm.auto_arima(
                data,
                seasonal=False,
                stepwise=True,
                trace=True,
                error_action='ignore',
                suppress_warnings=True,
                max_p=10,      # 最大 p 值
                max_q=10,      # 最大 q 值
                max_d=3,       # 最大差分阶数
                start_p=0,
                start_q=0,
                start_d=0,
                test='adf',       # 单位根检验
                n_jobs=-1         # 并行计算
            )
            self.best_order = self.model.order
            print(f"最优参数：p={self.best_order[0]}, d={self.best_order[1]}, q={self.best_order[2]}")
        else:
            print(f"使用指定参数训练 ARIMA{self.order} 模型...")
            self.model = ARIMA(data, order=self.order)
            self.results = self.model.fit()
            self.best_order = self.order

        if not self.auto_order:
            print("模型训练完成")
    
    def predict(self, steps: int = 7) -> np.ndarray:
        """
        预测未来价格
        
        Args:
            steps: 预测步数
            
        Returns:
            预测值数组
        """
        if self.auto_order:
            forecast = self.model.predict(n_periods=steps) # type: ignore
        else:
            forecast = self.results.forecast(steps=steps) # type: ignore
        
        return np.array(forecast)
    
    def get_confidence_interval(self, steps: int = 7, alpha: float = 0.05) -> tuple:
        """
        获取预测的置信区间

        Args:
            steps: 预测步数
            alpha: 显著性水平

        Returns:
            (lower_bound, upper_bound) 元组
        """
        if self.auto_order:
            pred = self.model.predict(n_periods=steps, return_conf_int=True) # type: ignore
            forecast = pred[0]
            conf_int = pred[1]
            lower = conf_int[:, 0]
            upper = conf_int[:, 1]
        else:
            # 使用 get_forecast() 方法，更优雅地计算置信区间
            forecast_result = self.results.get_forecast(steps=steps) # type: ignore
            conf_int = forecast_result.conf_int(alpha=alpha)
            lower = conf_int.iloc[:, 0]
            upper = conf_int.iloc[:, 1]

        return lower, upper


if __name__ == "__main__":
    # 测试代码
    from data_loader import StockDataLoader
    
    loader = StockDataLoader()
    prices = loader.get_close_prices("AAPL", "2023-01-01", "2024-12-31")
    
    model = ARIMAModel(auto_order=True)
    model.fit(prices)
    
    forecast = model.predict(steps=7)
    print(f"\n未来 7 天预测价格：")
    for i, price in enumerate(forecast, 1):
        print(f"第{i}天：${price:.2f}")
