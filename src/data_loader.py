"""
数据获取与缓存模块
使用 akshare 获取 A 股和美股历史数据，并本地缓存为 CSV
支持代理、超时处理和重试机制
"""

import os
import time
import pandas as pd
import akshare as ak
import requests
from functools import partial
from unittest.mock import patch
from datetime import datetime


class StockDataLoader:
    """股票数据加载器，支持获取和缓存"""
    
    def __init__(self, cache_dir: str = "data", timeout: int = 10, 
                 max_retries: int = 5, use_proxy: bool = False):
        """
        初始化数据加载器
        
        Args:
            cache_dir: 缓存目录路径
            timeout: 请求超时时间（秒）
            max_retries: 最大重试次数
            use_proxy: 是否使用代理
        """
        self.cache_dir = cache_dir
        self.timeout = timeout
        self.max_retries = max_retries
        self.use_proxy = use_proxy
        self.proxy = None
        os.makedirs(cache_dir, exist_ok=True)
        
        if use_proxy:
            self.proxy = self._get_proxy()
    
    def _get_proxy(self) -> dict:
        """获取代理（可根据需要扩展）"""
        return {}
    
    def _is_a_share(self, ticker: str) -> bool:
        """判断是否为 A 股股票代码"""
        return ticker.endswith(".SS") or ticker.endswith(".SZ") or \
               (ticker.isdigit() and (ticker.startswith("6") or ticker.startswith("0") or ticker.startswith("3")))
    
    def _is_us_stock(self, ticker: str) -> bool:
        """判断是否为美股股票代码"""
        return ticker.isalpha() and len(ticker) <= 5
    
    def _get_cache_path(self, ticker: str, start_date: str, end_date: str) -> str:
        """生成缓存文件路径"""
        safe_ticker = ticker.replace(".", "_")
        return os.path.join(self.cache_dir, f"{safe_ticker}_{start_date}_{end_date}.csv")
    
    def _find_cached_data(self, ticker: str, start_date: str, end_date: str) -> str | None:
        """查找匹配的缓存文件"""
        safe_ticker = ticker.replace(".", "_")
        expected_suffix = f"_{start_date}_{end_date}.csv"
        for filename in os.listdir(self.cache_dir):
            if filename.startswith(f"{safe_ticker}_") and filename.endswith(expected_suffix):
                return os.path.join(self.cache_dir, filename)
        return None
    
    def _fetch_with_retry(self, fetch_func, ticker: str) -> pd.DataFrame:
        """
        通用重试逻辑
        
        Args:
            fetch_func: 实际的数据获取函数
            ticker: 股票代码
        """
        retry_list = [ticker]
        
        for retry in range(self.max_retries):
            if not retry_list:
                break
            
            current_retry = retry_list.copy()
            retry_list = []
            
            for code in current_retry:
                try:
                    # 创建带超时的 session
                    session = requests.Session()
                    if self.proxy:
                        session.proxies.update(self.proxy)
                    
                    timeout_get = partial(session.get, timeout=self.timeout)
                    
                    with patch('requests.get', new=timeout_get):
                        df = fetch_func(code)
                    
                    if df.empty:
                        raise ValueError(f"无法获取股票 {code} 的数据")
                    
                    print(f"成功下载股票 {code} 的数据，共 {len(df)} 条记录")
                    return df
                    
                except requests.exceptions.RequestException as e:
                    print(f"股票 {code} 网络请求失败：{e}")
                    retry_list.append(code)
                except Exception as e:
                    print(f"股票 {code} 获取失败：{e}")
                    retry_list.append(code)
            
            if retry_list:
                wait_time = 3 * (retry + 1)
                print(f"等待 {wait_time} 秒后重试... (第 {retry + 1}/{self.max_retries} 次)")
                time.sleep(wait_time)
        
        if retry_list:
            raise RuntimeError(f"以下股票最终下载失败：{retry_list}")
        
        return pd.DataFrame()
    
    def _download_a_share(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        """
        下载 A 股股票数据（使用 akshare）
        
        Args:
            ticker: 股票代码（不含后缀）
            start_date: 开始日期 (YYYY-MM-DD)
            end_date: 结束日期 (YYYY-MM-DD)
        """
        print(f"从 AkShare 下载 A 股数据：{ticker}, 范围：{start_date} 至 {end_date}")
        
        def fetch(code):
            return ak.stock_zh_a_hist(
                symbol=code,
                period="daily",
                start_date=start_date.replace("-", ""),  # 使用 start_date
                end_date=end_date.replace("-", ""),      # 使用 end_date
                adjust="qfq"
            )

        df = self._fetch_with_retry(fetch, ticker)

        if df.empty:
            return df

        # 重命名列名
        df = df.rename(columns={
            "日期": "Date",
            "开盘": "Open",
            "收盘": "Close",
            "最高": "High",
            "最低": "Low",
            "成交量": "Volume",
            "成交额": "Turnover"
        })

        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
        
        # 裁剪到指定的日期范围
        df = df[(df.index >= start_date) & (df.index <= end_date)]

        return df[["Open", "High", "Low", "Close", "Volume"]]
    
    def _download_us_stock(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        """
        下载美股股票数据（使用 akshare）
        
        Args:
            ticker: 股票代码
            start_date: 开始日期 (YYYY-MM-DD)
            end_date: 结束日期 (YYYY-MM-DD)
        """
        print(f"从 AkShare 下载美股数据：{ticker}, 范围：{start_date} 至 {end_date}")
        
        def fetch(code):
            return ak.stock_us_hist(
                symbol=code,
                period="daily",
                start_date=start_date.replace("-", ""),  # 使用 start_date
                end_date=end_date.replace("-", ""),      # 使用 end_date
                adjust="qfq"
            )
        
        df = self._fetch_with_retry(fetch, ticker)
        
        if df.empty:
            return df
        
        # 重命名列名
        df = df.rename(columns={
            "日期": "Date",
            "开盘": "Open",
            "收盘": "Close",
            "最高": "High",
            "最低": "Low",
            "成交量": "Volume",
            "成交额": "Turnover"
        })
        
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
        
        # 裁剪到指定的日期范围
        df = df[(df.index >= start_date) & (df.index <= end_date)]

        return df[["Open", "High", "Low", "Close", "Volume"]]

    def download(self, ticker: str, start_date: str, end_date: str,
                 use_cache: bool = True) -> pd.DataFrame:
        """
        下载股票数据（自动识别 A 股或美股）
        
        Args:
            ticker: 股票代码 (如：AAPL, 600519.SS)
            start_date: 开始日期 (YYYY-MM-DD)
            end_date: 结束日期 (YYYY-MM-DD)
            use_cache: 是否使用缓存
        """
        # 检查缓存
        if use_cache:
            cache_path = self._find_cached_data(ticker, start_date, end_date)
            if cache_path and os.path.exists(cache_path):
                print(f"从缓存加载数据：{cache_path}")
                df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                return df
        
        # 根据股票代码选择数据源
        if self._is_a_share(ticker):
            code = ticker.split(".")[0]  # 移除后缀
            df = self._download_a_share(code, start_date, end_date)
        elif self._is_us_stock(ticker):
            df = self._download_us_stock(ticker, start_date, end_date)
        else:
            # 默认尝试 A 股
            code = ticker.split(".")[0] if "." in ticker else ticker
            df = self._download_a_share(code, start_date, end_date)
        
        if df.empty:
            raise ValueError(f"无法获取股票 {ticker} 的数据，请检查股票代码是否正确")
        
        # 保存到缓存
        if use_cache:
            cache_path = self._get_cache_path(ticker, start_date, end_date)
            df.to_csv(cache_path)
            print(f"数据已缓存到：{cache_path}")
        
        return df
    
    def get_close_prices(self, ticker: str, start_date: str, end_date: str,
                         use_cache: bool = True) -> pd.Series:
        """
        获取收盘价序列
        """
        df = self.download(ticker, start_date, end_date, use_cache)
        return df['Close']


if __name__ == "__main__":
    # 测试代码
    loader = StockDataLoader(max_retries=5, timeout=15)
    
    # 测试 A 股
    print("=" * 50)
    print("测试 A 股：贵州茅台 (600519.SS)")
    print("=" * 50)
    prices = loader.get_close_prices("600519.SS", "2024-01-01", "2026-01-01")
    print(f"获取到 {len(prices)} 条数据")
    print(prices.tail())
    
    # 测试美股
    print("\n" + "=" * 50)
    print("测试美股：苹果公司 (AAPL)")
    print("=" * 50)
    prices = loader.get_close_prices("AAPL", "2024-01-01", "2026-01-01")
    print(f"获取到 {len(prices)} 条数据")
    print(prices.tail())
