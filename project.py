from pandas_datareader import data as pdr
import datetime as dt
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
from arch import arch_model
from sklearn.metrics import mean_squared_error
import yfinance as yf

CSV_FILE = "dgs10_yields.csv"

def get_interest_rate_data(start: dt.datetime, end: dt.datetime) -> pd.DataFrame:
    """
    Fetch the 10-Year Treasury Constant Maturity Rate (DGS10) from FRED.
    Removes any missing values from the dataset.
    """
    try:
        yields = pdr.DataReader('DGS10', 'fred', start, end)
        yields = yields.dropna()
        return yields
    except Exception as e:
        print("Failed to download data:", e)
        return pd.DataFrame()

def load_data(start: dt.datetime, end: dt.datetime, force_download: bool=False) -> pd.DataFrame:
    """Load interest rate data from CSV or download if not available."""
    if force_download or not os.path.exists(CSV_FILE) or os.path.getsize(CSV_FILE) == 0:
        print("Downloading data from FRED...")
        interest_rate_data = get_interest_rate_data(start, end)
        if not interest_rate_data.empty:
            interest_rate_data.to_csv(CSV_FILE)
            print(f"Data saved to {CSV_FILE}")
        else:
            print("No data downloaded.")
    else:
        print(f"Loading data from {CSV_FILE}...")
        interest_rate_data = pd.read_csv(CSV_FILE, parse_dates=True, index_col=0)
    return interest_rate_data

def sample_data(yields: pd.DataFrame, freq: str='D') -> pd.DataFrame:
    """Resample the interest rate data."""
    return yields.resample(freq).last()

def check_stationarity(yield_data: pd.DataFrame) -> None:
    """Check stationarity using ADF test and plot ACFs."""
    yield_changes = yield_data['DGS10_Change'].dropna()
    
    adf_res = adfuller(yield_changes)
    print("--- Augmented Dickey-Fuller Test Results ---")
    print('ADF stat:', adf_res[0], 'p-value:', adf_res[1])
    if adf_res[1] < 0.05:
        print("The time series is stationary.")
    else:
        print("The time series is non-stationary.")
    print("-------------------------------------------")
    
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    plot_acf(yield_changes, lags=40, ax=axes[0])
    axes[0].set_title('ACF of 10-Year Treasury Yield Changes')
    plot_acf(yield_changes**2, lags=40, ax=axes[1])
    axes[1].set_title('ACF of Squared 10-Year Treasury Yield Changes')
    plt.tight_layout()
    plt.show()

def fit_garch_model(yield_data: pd.DataFrame, model: str = 'GARCH(1,1)'):
    """Fit various ARCH/GARCH-family models to yield changes."""
    y = yield_data['DGS10_Change'].dropna()
    model = model.upper()
    
    if model == 'GARCH(1,1)':
        am = arch_model(y, mean='Constant', vol='GARCH', p=1, q=1, dist='skewt')
    elif model == 'ARMA-GARCH(1,1)' or model == 'AR-GARCH(1,1)':
        am = arch_model(y, mean='ARX', lags=1, vol='GARCH', p=1, q=1, dist='skewt')
    elif model == 'EGARCH(1,1)':
        am = arch_model(y, mean='Constant', vol='EGARCH', p=1, q=1, dist='skewt')
    elif model == 'GJR-GARCH(1,1)':
        am = arch_model(y, mean='Constant', vol='GARCH', p=1, o=1, q=1, dist='skewt')
    elif model == 'ARCH(1)':
        am = arch_model(y, mean='Constant', vol='ARCH', p=1, dist='skewt')
    elif model == 'HARCH':
        am = arch_model(y, mean='Constant', vol='HARCH', lags=[1,5,22], dist='skewt')
    elif model == 'IGARCH':
        am = arch_model(y, mean='Constant', vol='GARCH', p=1, q=1, power=2.0, dist='skewt', o=0)
        am.volatility._constraints = None
    else:
        raise ValueError(f"Unknown model: {model}")
    
    res = am.fit(disp='off')
    return am, res

def check_model_diagnostics(res) -> None:
    """Plot standardized residuals and their ACFs."""
    std_resid = res.std_resid
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    axes[0].plot(std_resid)
    axes[0].set_title('Standardized Residuals')
    plot_acf(std_resid, lags=40, ax=axes[1])
    axes[1].set_title('ACF of Standardized Residuals')
    plot_acf(std_resid**2, lags=40, ax=axes[2])
    axes[2].set_title('ACF of Squared Standardized Residuals')
    plt.tight_layout()
    plt.show()

def get_treasury_etf_data(tickers: list, start: dt.datetime, end: dt.datetime) -> dict:
    """
    Download treasury ETF price data using yfinance.
    
    Parameters:
        tickers: List of ETF ticker symbols
        start: Start date
        end: End date
    
    Returns:
        dict: Dictionary with ticker as key and DataFrame as value
    """
    etf_data = {}
    for ticker in tickers:
        try:
            print(f"Downloading {ticker} data...")
            # Use Ticker object and history method for more reliable downloads
            ticker_obj = yf.Ticker(ticker)
            data = ticker_obj.history(start=start, end=end, auto_adjust=True)
            
            if not data.empty and 'Close' in data.columns:
                etf_data[ticker] = data['Close']
                print(f"Successfully downloaded {len(data)} data points for {ticker}")
            else:
                print(f"Warning: No data for {ticker}")
        except Exception as e:
            print(f"Error downloading {ticker}: {e}")
            # Try alternative method
            try:
                print(f"Trying alternative download method for {ticker}...")
                data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
                if not data.empty:
                    if 'Close' in data.columns:
                        etf_data[ticker] = data['Close']
                    elif isinstance(data.columns, pd.MultiIndex):
                        etf_data[ticker] = data['Close'][ticker]
                    print(f"Successfully downloaded {len(data)} data points for {ticker}")
                else:
                    print(f"Warning: Still no data for {ticker}")
            except Exception as e2:
                print(f"Alternative method also failed for {ticker}: {e2}")
    
    return etf_data
    
    return etf_data

def rolling_volatility_forecast(yield_changes: pd.Series, model: str, window: int = 500, horizon: int = 1):
    """
    Perform rolling GARCH volatility forecasts.
    
    Returns:
        pd.DataFrame: Contains forecasted volatility (std dev)
    """
    n = len(yield_changes)
    forecasts = []
    forecast_dates = []
    
    for start in range(n - window - horizon + 1):
        train = yield_changes.iloc[start:start + window]
        
        try:
            am, res = fit_garch_model(train.to_frame(name='DGS10_Change'), model=model)
            fcast = res.forecast(horizon=horizon, reindex=False)
            # Convert variance to volatility (standard deviation)
            vol_forecast = np.sqrt(fcast.variance.values[-1][0])
            forecasts.append(vol_forecast)
            forecast_dates.append(yield_changes.index[start + window])
        except:
            forecasts.append(np.nan)
            forecast_dates.append(yield_changes.index[start + window])
    
    forecast_df = pd.DataFrame({
        'Forecasted_Vol': forecasts
    }, index=forecast_dates)
    
    return forecast_df

def implement_volatility_strategy(volatility_df: pd.DataFrame, etf_data: dict, 
                                  long_duration_ticker: str, short_duration_ticker: str,
                                  threshold_percentile: float = 50):
    """
    Implement trading strategy based on volatility forecasts.
    
    Strategy:
    - Low volatility (below median): Hold long-duration treasury ETF
    - High volatility (above median): Hold short-duration treasury ETF
    
    Parameters:
        volatility_df: DataFrame with forecasted volatility
        etf_data: Dictionary with ETF price data
        long_duration_ticker: Ticker for long-duration ETF (e.g., 'TLT')
        short_duration_ticker: Ticker for short-duration ETF (e.g., 'SHY')
        threshold_percentile: Percentile for volatility threshold (default 50 = median)
    
    Returns:
        pd.DataFrame: Strategy positions and returns
    """
    # Calculate volatility threshold
    vol_threshold = volatility_df['Forecasted_Vol'].quantile(threshold_percentile / 100)
    
    # Create signal: 1 for long-duration, 0 for short-duration
    volatility_df['Signal'] = (volatility_df['Forecasted_Vol'] < vol_threshold).astype(int)
    volatility_df['Position'] = volatility_df['Signal'].map({1: long_duration_ticker, 0: short_duration_ticker})
    
    # Merge with ETF price data
    long_etf = etf_data[long_duration_ticker].reindex(volatility_df.index, method='ffill')
    short_etf = etf_data[short_duration_ticker].reindex(volatility_df.index, method='ffill')
    
    # Calculate daily returns for each ETF
    long_returns = long_etf.pct_change()
    short_returns = short_etf.pct_change()
    
    # Calculate strategy returns based on position
    strategy_returns = volatility_df['Signal'] * long_returns + (1 - volatility_df['Signal']) * short_returns
    
    # Create results DataFrame
    results = pd.DataFrame({
        'Forecasted_Vol': volatility_df['Forecasted_Vol'],
        'Signal': volatility_df['Signal'],
        'Position': volatility_df['Position'],
        'Long_ETF_Price': long_etf,
        'Short_ETF_Price': short_etf,
        'Long_ETF_Returns': long_returns,
        'Short_ETF_Returns': short_returns,
        'Strategy_Returns': strategy_returns,
        'Cumulative_Strategy_Returns': (1 + strategy_returns).cumprod(),
        'Cumulative_Long_Returns': (1 + long_returns).cumprod(),
        'Cumulative_Short_Returns': (1 + short_returns).cumprod()
    })
    
    return results, vol_threshold

def calculate_strategy_metrics(results: pd.DataFrame):
    """
    Calculate performance metrics for the trading strategy.
    
    Returns:
        dict: Performance metrics
    """
    strategy_returns = results['Strategy_Returns'].dropna()
    long_returns = results['Long_ETF_Returns'].dropna()
    short_returns = results['Short_ETF_Returns'].dropna()
    
    # Annualized returns (assuming daily data, ~252 trading days)
    total_days = len(strategy_returns)
    years = total_days / 252
    
    strategy_total_return = (results['Cumulative_Strategy_Returns'].iloc[-1] - 1) * 100
    long_total_return = (results['Cumulative_Long_Returns'].iloc[-1] - 1) * 100
    short_total_return = (results['Cumulative_Short_Returns'].iloc[-1] - 1) * 100
    
    strategy_annual_return = ((1 + strategy_total_return/100) ** (1/years) - 1) * 100
    long_annual_return = ((1 + long_total_return/100) ** (1/years) - 1) * 100
    short_annual_return = ((1 + short_total_return/100) ** (1/years) - 1) * 100
    
    # Volatility (annualized)
    strategy_vol = strategy_returns.std() * np.sqrt(252) * 100
    long_vol = long_returns.std() * np.sqrt(252) * 100
    short_vol = short_returns.std() * np.sqrt(252) * 100
    
    # Sharpe ratio
    strategy_sharpe = strategy_annual_return / strategy_vol if strategy_vol > 0 else 0
    long_sharpe = long_annual_return / long_vol if long_vol > 0 else 0
    short_sharpe = short_annual_return / short_vol if short_vol > 0 else 0
    
    # Maximum drawdown
    cumulative = results['Cumulative_Strategy_Returns'].fillna(method='ffill')
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min() * 100
    
    long_cumulative = results['Cumulative_Long_Returns'].fillna(method='ffill')
    long_running_max = long_cumulative.expanding().max()
    long_drawdown = (long_cumulative - long_running_max) / long_running_max
    long_max_drawdown = long_drawdown.min() * 100
    
    metrics = {
        'Strategy': {
            'Total Return (%)': strategy_total_return,
            'Annualized Return (%)': strategy_annual_return,
            'Annualized Volatility (%)': strategy_vol,
            'Sharpe Ratio': strategy_sharpe,
            'Max Drawdown (%)': max_drawdown
        },
        'Long Duration ETF': {
            'Total Return (%)': long_total_return,
            'Annualized Return (%)': long_annual_return,
            'Annualized Volatility (%)': long_vol,
            'Sharpe Ratio': long_sharpe,
            'Max Drawdown (%)': long_max_drawdown
        },
        'Short Duration ETF': {
            'Total Return (%)': short_total_return,
            'Annualized Return (%)': short_annual_return,
            'Annualized Volatility (%)': short_vol,
            'Sharpe Ratio': short_sharpe
        }
    }
    
    return metrics

def plot_strategy_results(results: pd.DataFrame, vol_threshold: float):
    """Plot strategy performance and positions."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    
    # Plot 1: Cumulative returns
    axes[0].plot(results.index, results['Cumulative_Strategy_Returns'], 
                 label='Volatility Strategy', linewidth=2, color='green')
    axes[0].plot(results.index, results['Cumulative_Long_Returns'], 
                 label='Long Duration ETF (Buy & Hold)', linewidth=1.5, alpha=0.7, color='blue')
    axes[0].plot(results.index, results['Cumulative_Short_Returns'], 
                 label='Short Duration ETF (Buy & Hold)', linewidth=1.5, alpha=0.7, color='orange')
    axes[0].set_title('Cumulative Returns: Volatility Strategy vs Buy & Hold', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Cumulative Return')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Forecasted volatility with threshold
    axes[1].plot(results.index, results['Forecasted_Vol'], label='Forecasted Volatility', color='red')
    axes[1].axhline(y=vol_threshold, color='black', linestyle='--', label=f'Threshold ({vol_threshold:.4f})')
    axes[1].fill_between(results.index, 0, vol_threshold, alpha=0.2, color='green', label='Low Vol (Long Duration)')
    axes[1].fill_between(results.index, vol_threshold, results['Forecasted_Vol'].max(), 
                         alpha=0.2, color='orange', label='High Vol (Short Duration)')
    axes[1].set_title('Forecasted Volatility and Position Signals', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Volatility (Std Dev)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Plot 3: Position allocation over time
    axes[2].fill_between(results.index, 0, results['Signal'], 
                         alpha=0.5, color='blue', label='Long Duration Position')
    axes[2].fill_between(results.index, 0, 1-results['Signal'], 
                         alpha=0.5, color='orange', label='Short Duration Position')
    axes[2].set_title('Position Allocation Over Time', fontsize=14, fontweight='bold')
    axes[2].set_ylabel('Position (1 = 100%)')
    axes[2].set_ylim([0, 1])
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def main():
    # Define date range
    start = dt.datetime(2010, 1, 1)
    end = dt.datetime.now()
    show_model_diagnostics = False
    
    # Load or download interest rate data
    rates_raw = load_data(start, end, force_download=False)
    if rates_raw.empty:
        return
    
    # Sample daily data
    rates = sample_data(rates_raw, freq='D')
    rates['DGS10_Change'] = rates['DGS10'].diff() * 100 # apply scaling factor
    
    # Stationarity check
    if show_model_diagnostics:
        check_stationarity(rates)
    
    # Fit GARCH model
    model = 'ARMA-GARCH(1,1)'
    print(f"--- Fitting {model} Model ---")
    am, res = fit_garch_model(rates, model=model)
    print(res.summary())
    print("---------------------------------")
    
    if show_model_diagnostics:
        check_model_diagnostics(res)
    
    # Rolling volatility forecast for trading strategy
    print("\n--- Rolling Volatility Forecast for Trading ---")
    window = min(500, len(rates['DGS10_Change'].dropna()) // 4)
    volatility_forecast = rolling_volatility_forecast(
        rates['DGS10_Change'].dropna(), 
        model=model, 
        window=window, 
        horizon=1
    )
    print(f"Generated {len(volatility_forecast)} volatility forecasts")
    print("------------------------------------------------")
    
    # Download treasury ETF data
    print("\n--- Downloading Treasury ETF Data ---")
    long_duration_etf = 'TLT'
    short_duration_etf = 'SHY'
    
    etf_data = get_treasury_etf_data(
        [long_duration_etf, short_duration_etf], 
        start, 
        end
    )
    print("-------------------------------------")

    print(yf.__version__)
    
    if len(etf_data) < 2:
        print("Error: Could not download ETF data. Exiting.")
        return
    
    # Implement trading strategy
    print("\n--- Implementing Volatility-Based Trading Strategy ---")
    strategy_results, vol_threshold = implement_volatility_strategy(
        volatility_forecast, 
        etf_data,
        long_duration_etf,
        short_duration_etf,
        threshold_percentile=50  # Use median as threshold
    )
    print(f"Volatility threshold: {vol_threshold:.4f}")
    print("------------------------------------------------------")
    
    # Calculate and display performance metrics
    print("\n--- Strategy Performance Metrics ---")
    metrics = calculate_strategy_metrics(strategy_results)
    
    for strategy_name, strategy_metrics in metrics.items():
        print(f"\n{strategy_name}:")
        for metric_name, value in strategy_metrics.items():
            if 'Ratio' in metric_name:
                print(f"  {metric_name}: {value:.4f}")
            else:
                print(f"  {metric_name}: {value:.2f}")
    print("------------------------------------")
    
    # Calculate position statistics
    total_days = len(strategy_results)
    long_duration_days = strategy_results['Signal'].sum()
    short_duration_days = total_days - long_duration_days
    
    print(f"\n--- Position Statistics ---")
    print(f"Total trading days: {total_days}")
    print(f"Days in long duration ETF ({long_duration_etf}): {long_duration_days} ({long_duration_days/total_days*100:.1f}%)")
    print(f"Days in short duration ETF ({short_duration_etf}): {short_duration_days} ({short_duration_days/total_days*100:.1f}%)")
    print("---------------------------")
    
    # Plot results
    plot_strategy_results(strategy_results, vol_threshold)

if __name__ == "__main__":
    main()