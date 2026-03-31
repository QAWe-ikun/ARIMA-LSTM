"""
股票价格预测主程序
使用 ARIMA 和 LSTM 模型预测未来 7 天股票价格
"""

import os
import sys
import random
import numpy as np

# 设置随机种子，确保结果可复现
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# 必须在导入 TensorFlow 之前设置环境变量
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
os.environ['PYTHONHASHSEED'] = str(SEED)

import warnings
warnings.filterwarnings('ignore')

import argparse

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data_loader import StockDataLoader
from src.arima_model import ARIMAModel
from src.lstm_model import LSTMModel
from src.evaluator import ModelEvaluator


def main():
    """主函数"""
    # 命令行参数解析
    parser = argparse.ArgumentParser(description='股票价格预测系统')
    parser.add_argument('--ticker', type=str, default='600519.SS',
                       help='股票代码 (默认：600519.SS 贵州茅台)')
    parser.add_argument('--start', type=str, default='2024-01-01',
                       help='开始日期 (格式：YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default='2026-01-01',
                       help='结束日期 (格式：YYYY-MM-DD)')
    parser.add_argument('--forecast_days', type=int, default=7,
                       help='预测天数 (默认：7)')
    parser.add_argument('--no_cache', action='store_true',
                       help='不使用本地缓存')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("股票价格预测系统")
    print("=" * 60)
    print(f"股票代码：{args.ticker}")
    print(f"数据范围：{args.start} 至 {args.end}")
    print(f"预测天数：{args.forecast_days}")
    print("=" * 60)
    
    # 1. 加载数据
    print("\n[1/4] 加载股票数据...")
    loader = StockDataLoader(cache_dir="data")
    prices = loader.get_close_prices(
        args.ticker, 
        args.start, 
        args.end, 
        use_cache=not args.no_cache
    )
    print(f"获取到 {len(prices)} 条历史数据")
    print(f"价格范围：${prices.min():.2f} - ${prices.max():.2f}")
    
    # 用最后 7 天作为测试集进行评估
    test_size = args.forecast_days
    train_prices = prices[:-test_size]
    actual_future = np.array(prices[-test_size:].values)

    # 2. ARIMA 模型预测
    print("\n[2/4] 训练 ARIMA 模型...")
    arima_model = ARIMAModel(auto_order=True)
    arima_model.fit(train_prices)
    arima_pred = arima_model.predict(steps=args.forecast_days)
    print("ARIMA 预测完成")

    # 3. LSTM 模型预测
    print("\n[3/4] 训练 LSTM 模型...")
    lstm_model = LSTMModel(lookback=min(60, len(train_prices)-1), units=50, dropout=0.2, epochs=50, seed=SEED)
    lstm_model.fit(train_prices)
    lstm_pred = lstm_model.predict(train_prices, steps=args.forecast_days)
    print("LSTM 预测完成")

    # 4. 评估与可视化
    print("\n[4/4] 评估模型性能...")
    evaluator = ModelEvaluator(save_dir="results")
    
    print(f"\n测试集：最后 {test_size} 天")
    print(f"真实价格范围：${actual_future.min():.2f} - ${actual_future.max():.2f}")
    
    # 计算预测值与真实值的误差
    comparison = evaluator.compare_models(actual_future, arima_pred, lstm_pred)

    evaluator.print_metrics_table(comparison)

    # 绘制预测结果
    print("\n生成可视化图表...")
    evaluator.plot_predictions(
        historical_prices=prices,
        arima_pred=arima_pred,
        lstm_pred=lstm_pred,
        actual_future=actual_future,
        ticker=args.ticker,
        save=True
    )

    # 绘制指标对比
    evaluator.plot_metrics_comparison(
        metrics_df=comparison,
        ticker=args.ticker,
        save=True
    )
    
    # 输出预测结果
    print("\n" + "=" * 80)
    print("未来 7 天价格预测")
    print("=" * 80)
    print(f"{'天数':<8} {'ARIMA 预测':<15} {'LSTM 预测':<15} {'真实值':<15}")
    print("-" * 60)
    for i in range(args.forecast_days):
        actual_str = f"${actual_future[i]:>10.2f}" if i < len(actual_future) else "N/A"
        print(f"第{i+1}天    ${arima_pred[i]:>10.2f}      ${lstm_pred[i]:>10.2f}      {actual_str}")
    print("=" * 80)
    
    print("\n预测完成！图表已保存到 results/ 目录")


if __name__ == "__main__":
    main()
