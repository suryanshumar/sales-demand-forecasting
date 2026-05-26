import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# ==========================================
# 1. DATABASE SETUP & SQL FETCHING
# ==========================================
def setup_database():
    conn = sqlite3.connect("business_data.db")
    cursor = conn.cursor()
    
    # Read and execute our SQL schema
    with open("schema.sql", "r") as f:
        cursor.executescript(f.read())
        
    # Generate mock historical daily data for 200 days
    np.random.seed(42)
    dates = pd.date_range(start="2025-01-01", periods=200)
    
    # Simulate a rising trend with a bit of noise (randomness)
    base_sales = np.linspace(100, 250, 200) 
    noise = np.random.normal(0, 15, 200)
    units_sold = (base_sales + noise).astype(int)
    
    # Simple holiday logic (every 15th day is a holiday)
    holidays = [1 if i % 15 == 0 else 0 for i in range(200)]
    
    # Insert data into SQL
    cursor.execute("DELETE FROM daily_sales") # Clear old data if any
    for d, u, h in zip(dates, units_sold, holidays):
        cursor.execute(
            "INSERT INTO daily_sales (sale_date, units_sold, revenue, is_holiday) VALUES (?, ?, ?, ?)",
            (d.strftime("%Y-%m-%d"), int(u), float(u * 15.5), h)
        )
    conn.commit()
    conn.close()

# Run database setup
setup_database()

# ==========================================
# 2. DATA CLEANING & FEATURE ENGINEERING
# ==========================================
def load_and_engineer_data():
    conn = sqlite3.connect("business_data.db")
    
    # Extract data directly using a SQL Query
    df = pd.read_sql_query("SELECT * FROM daily_sales", conn)
    conn.close()
    
    # Convert date column to datetime object
    df['sale_date'] = pd.to_datetime(df['sale_date'])
    df.set_index('sale_date', inplace=True)
    
    # Feature Engineering: 7-day moving average to smooth out noise
    df['rolling_avg_7d'] = df['units_sold'].rolling(window=7, min_periods=1).mean()
    
    # Feature Engineering: Extract Day of Week (0=Monday, 6=Sunday)
    df['day_of_week'] = df.index.dayofweek
    
    return df

df = load_and_engineer_data()
print("Data Sample with Engineered Features:")
print(df.head(10))

# ==========================================
# 3. MODEL TRAINING & FORECASTING
# ==========================================
def generate_forecast(df, forecast_days=30):
    # Fit the Holt's Linear Trend Model
    model = ExponentialSmoothing(df['units_sold'], trend='add', seasonal=None)
    fitted_model = model.fit()
    
    # Forecast the next 30 days
    forecast = fitted_model.forecast(steps=forecast_days)
    
    # Create future date index
    future_dates = pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=forecast_days)
    forecast_df = pd.DataFrame({'forecasted_units': forecast}, index=future_dates)
    
    return fitted_model, forecast_df

fitted_model, forecast_df = generate_forecast(df)

# ==========================================
# 4. BUSINESS-FRIENDLY VISUALIZATION
# ==========================================
def plot_results(df, forecast_df):
    plt.figure(figsize=(12, 6))
    
    # Plot historical actual sales
    plt.plot(df.index, df['units_sold'], label='Historical Actual Sales', color='#1f77b4', alpha=0.6)
    
    # Plot smoothed rolling average
    plt.plot(df.index, df['rolling_avg_7d'], label='7-Day Moving Average', color='#ff7f0e', linestyle='--')
    
    # Plot future predictions
    plt.plot(forecast_df.index, forecast_df['forecasted_units'], label='30-Day Future Forecast', color='#2ca02c', linewidth=2.5)
    
    plt.title('Business Sales & Demand Forecast', fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Units Sold', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='upper left')
    
    # Save the output image
    plt.savefig('sales_forecast_output.png', dpi=300)
    plt.show()

plot_results(df, forecast_df)
print("\n30-Day Future Demand Prediction Complete! Chart saved as 'sales_forecast_output.png'.")