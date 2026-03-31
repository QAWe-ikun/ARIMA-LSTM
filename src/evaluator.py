"""
评估与可视化模块
计算 MAE、RMSE 指标，绘制对比图表
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import os


class ModelEvaluator:
    """模型评估器"""

    def __init__(self, save_dir: str = "results"):
        """
        初始化评估器

        Args:
            save_dir: 图表保存目录
        """
        # 使用绝对路径
        self.save_dir = os.path.abspath(save_dir)
        os.makedirs(self.save_dir, exist_ok=True)
        print(f"图表保存目录：{self.save_dir}")
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    
    def calculate_metrics(self, actual: np.ndarray, predicted: np.ndarray) -> dict:
        """
        计算评估指标
        
        Args:
            actual: 实际值
            predicted: 预测值
            
        Returns:
            包含 MAE 和 RMSE 的字典
        """
        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        
        return {
            'MAE': mae,
            'RMSE': rmse
        }
    
    def compare_models(self, actual: np.ndarray, 
                       arima_pred: np.ndarray, 
                       lstm_pred: np.ndarray) -> pd.DataFrame:
        """
        对比两个模型的性能（使用真实值评估）
        
        Args:
            actual: 实际值
            arima_pred: ARIMA 预测值
            lstm_pred: LSTM 预测值
            
        Returns:
            对比结果 DataFrame
        """
        arima_metrics = self.calculate_metrics(actual, arima_pred)
        lstm_metrics = self.calculate_metrics(actual, lstm_pred)
        
        comparison = pd.DataFrame({
            'ARIMA': arima_metrics,
            'LSTM': lstm_metrics
        })
        
        return comparison
    
    def plot_predictions(self, historical_prices: pd.Series,
                         arima_pred: np.ndarray,
                         lstm_pred: np.ndarray,
                         actual_future: np.ndarray = None, # type: ignore
                         ticker: str = "Stock",
                         save: bool = True) -> None:
        """
        绘制预测结果对比图

        Args:
            historical_prices: 历史价格
            arima_pred: ARIMA 预测值
            lstm_pred: LSTM 预测值
            actual_future: 实际未来价格（如果有）
            ticker: 股票代码
            save: 是否保存图片
        """
        fig, axes = plt.subplots(1, 2, figsize=(18, 6))

        # 创建未来日期索引（连续日期，包含周末）
        last_date = historical_prices.index[-1]
        
        # 真实值的日期是历史数据最后的日期（回测测试集）
        if actual_future is not None:
            # 真实值对应的是历史数据最后的 test_size 天
            actual_dates = historical_prices.index[-len(actual_future):]
            future_dates = actual_dates
        else:
            future_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=len(arima_pred),
                freq='D'
            )

        # 图 1：预测对比
        ax1 = axes[0]

        # 绘制历史价格（最后 30 天）
        hist_dates = historical_prices.index[-30:]
        hist_values = historical_prices.values[-30:]
        ax1.plot(hist_dates, hist_values, label='历史价格', color='blue', linewidth=2, marker='o', markersize=4)

        # 绘制预测价格（独立显示，不连接历史）
        ax1.plot(future_dates, arima_pred,
                label='ARIMA 预测', color='red', linewidth=2, marker='s', markersize=8, alpha=0.8)
        ax1.plot(future_dates, lstm_pred,
                label='LSTM 预测', color='green', linewidth=2, marker='^', markersize=8, alpha=0.8)
        
        # 绘制真实值
        if actual_future is not None:
            ax1.plot(future_dates, actual_future, 'D-', label='真实值',
                    color='orange', linewidth=2, marker='D', markersize=8, alpha=0.6)

        ax1.set_xlabel('日期', fontsize=12)
        ax1.set_ylabel('价格', fontsize=12)
        ax1.set_title(f'{ticker} 股票价格预测对比', fontsize=14)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.tick_params(axis='x', rotation=45)

        # 图 2：预测值差异对比（使用折线图 + 填充）
        ax2 = axes[1]
        x = np.arange(1, len(arima_pred) + 1)
        
        # 绘制折线图
        ax2.plot(x, arima_pred, 'o-', label='ARIMA', color='red', linewidth=2, markersize=10, alpha=0.8)
        ax2.plot(x, lstm_pred, 's-', label='LSTM', color='green', linewidth=2, markersize=10, alpha=0.8)
        
        # 绘制真实值
        if actual_future is not None:
            ax2.plot(x, actual_future, '^-', label='真实值', color='blue', linewidth=2, markersize=10, alpha=0.8)
            # 填充预测值与真实值之间的区域
            ax2.fill_between(x, arima_pred, actual_future, alpha=0.2, color='red', label='ARIMA 误差')
            ax2.fill_between(x, lstm_pred, actual_future, alpha=0.2, color='green', label='LSTM 误差')
        
        ax2.set_xlabel('预测天数', fontsize=12)
        ax2.set_ylabel('价格', fontsize=12)
        ax2.set_title('未来 7 天预测值对比', fontsize=14)
        ax2.set_xticks(x)
        ax2.set_xticklabels([f'第{i}天' for i in x])
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for i, (a, l) in enumerate(zip(arima_pred, lstm_pred), 1):
            ax2.annotate(f'{a:.1f}', (i, a), textcoords="offset points", 
                        xytext=(-10, 5), ha='right', fontsize=8, color='red')
            ax2.annotate(f'{l:.1f}', (i, l), textcoords="offset points", 
                        xytext=(10, 5), ha='left', fontsize=8, color='green')
            if actual_future is not None:
                ax2.annotate(f'{actual_future[i-1]:.1f}', (i, actual_future[i-1]), 
                            textcoords="offset points", xytext=(0, -15), 
                            ha='center', fontsize=8, color='blue')
        
        plt.tight_layout()
        
        if save:
            save_path = os.path.join(self.save_dir, f'{ticker.replace(".", "_")}_prediction_comparison.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"图表已保存到：{save_path}")
        
        plt.show()
    
    def plot_metrics_comparison(self, metrics_df: pd.DataFrame, save: bool = True,
                                 ticker: str = "Stock") -> None:
        """
        绘制指标对比图
        
        Args:
            metrics_df: 指标对比 DataFrame
            save: 是否保存图片
            ticker: 股票代码
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x = np.arange(len(metrics_df))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, metrics_df['ARIMA'], width, 
                       label='ARIMA', color='steelblue', alpha=0.8)
        bars2 = ax.bar(x + width/2, metrics_df['LSTM'], width, 
                       label='LSTM', color='coral', alpha=0.8)
        
        ax.set_ylabel('误差值', fontsize=12)
        ax.set_title(f'{ticker} 模型性能对比 (MAE & RMSE)', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics_df.index, fontsize=12)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        
        # 在柱子上方添加数值标签
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.2f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        
        if save:
            save_path = os.path.join(self.save_dir, f'{ticker.replace(".", "_")}_metrics_comparison.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"图表已保存到：{save_path}")
        
        plt.show()
    
    def print_metrics_table(self, metrics_df: pd.DataFrame) -> None:
        """
        打印指标对比表格
        
        Args:
            metrics_df: 指标对比 DataFrame
        """
        print("\n" + "=" * 50)
        print("模型性能对比")
        print("=" * 50)
        print(metrics_df.to_string())
        print("=" * 50)
        
        # 标注最优模型
        for metric in metrics_df.index:
            best_model = metrics_df.loc[metric].idxmin()
            best_value = metrics_df.loc[metric, best_model]
            print(f"{metric}: {best_model} 更优 ({best_value:.4f})")


if __name__ == "__main__":
    # 测试代码
    evaluator = ModelEvaluator()
    
    # 模拟数据测试
    actual = np.array([100, 102, 101, 103, 105, 104, 106])
    arima_pred = np.array([99, 101, 100, 102, 104, 103, 105])
    lstm_pred = np.array([101, 103, 102, 104, 106, 105, 107])
    
    metrics = evaluator.calculate_metrics(actual, arima_pred)
    print(f"ARIMA 指标：{metrics}")
    
    comparison = evaluator.compare_models(actual, arima_pred, lstm_pred)
    evaluator.print_metrics_table(comparison)
