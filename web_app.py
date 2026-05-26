# import streamlit as st
# import pandas as pd
# import numpy as np
# import sqlite3
# import matplotlib.pyplot as plt
# from statsmodels.tsa.holtwinters import ExponentialSmoothing

# # Set up page config
# st.set_page_config(page_title="Sales & Demand Forecasting", layout="wide")

# st.title("🚀 Sales & Demand Forecasting")
# st.markdown("Transform your historical sales data into actionable future insights. Select a dataset below to begin.")

# # Create the two columns/options from your screenshot
# col1, col2 = st.columns(2)

# with col1:
#     st.subheader("📁 Option 1: Standard Dataset")
#     st.write("Use a generated standard historical business dataset.")
#     load_standard = st.button("Load Standard Dataset")

# with col2:
#     st.subheader("📊 Option 2: Upload Your Own")
#     uploaded_file = st.file_uploader("Upload a CSV or Excel file (InvoiceDate, Quantity columns)", type=["csv", "xlsx"])

# # Data Generation Logic (Same as your app.py)
# if load_standard or uploaded_file is not None:
#     st.success("Dataset loaded successfully!")
    
#     if load_standard:
#         # Generate mock data
#         np.random.seed(42)
#         dates = pd.date_range(start="2025-01-01", periods=200)
#         base_sales = np.linspace(100, 250, 200) 
#         noise = np.random.normal(0, 15, 200)
#         units_sold = (base_sales + noise).astype(int)
#         df = pd.DataFrame({'units_sold': units_sold}, index=dates)
#     else:
#         # Load user file
#         df = pd.read_csv(uploaded_file, parse_dates=['InvoiceDate'])
#         df.set_index('InvoiceDate', inplace=True)
    
#     # Feature Engineering
#     df['rolling_avg_7d'] = df['units_sold'].rolling(window=7, min_periods=1).mean()
    
#     # Modeling
#     model = ExponentialSmoothing(df['units_sold'], trend='add', seasonal=None)
#     fitted_model = model.fit()
#     forecast = fitted_model.forecast(steps=30)
#     future_dates = pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=30)
#     forecast_df = pd.DataFrame({'forecasted_units': forecast}, index=future_dates)
    
#     # Display Chart on the Web Page
#     fig, ax = plt.subplots(figsize=(12, 5))
#     ax.plot(df.index, df['units_sold'], label='Historical Actual Sales', color='#1f77b4', alpha=0.6)
#     ax.plot(df.index, df['rolling_avg_7d'], label='7-Day Moving Average', color='#ff7f0e', linestyle='--')
#     ax.plot(forecast_df.index, forecast_df['forecasted_units'], label='30-Day Future Forecast', color='#2ca02c', linewidth=2.5)
#     ax.set_title('Business Sales & Demand Forecast', fontsize=14, fontweight='bold')
#     ax.grid(True, linestyle=':', alpha=0.6)
#     ax.legend()
    
#     st.pyplot(fig)

import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Custom Page Setup
st.set_page_config(page_title="My Demand Predictor", page_icon="📈", layout="centered")

# Custom CSS styling to make it look unique
st.markdown("""
    <style>
    .main-title { font-size:40px !important; font-weight: bold; color: #4F8BF9; text-align: center; }
    .metric-box { padding: 15px; border-radius: 10px; background-color: #f0f2f6; margin: 10px 0; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">📈 Predictive Analytics: Sales & Demand Engine</p>', unsafe_allow_html=True)
st.write("---")

# 2. Sidebar Control Panel (Keeps the main screen clean)
st.sidebar.header("🕹️ Control Panel")
data_source = st.sidebar.radio("Select Data Source:", ("Use Simulated Factory Data", "Upload Business CSV File"))
forecast_horizon = st.sidebar.slider("Forecast Period (Days):", min_value=7, max_value=60, value=30)

# 3. Data Processing Pipeline
if data_source == "Use Simulated Factory Data":
    # Generate custom mock dataset
    np.random.seed(101)
    dates = pd.date_range(start="2025-01-01", periods=250)
    base = np.linspace(120, 300, 250) + (np.sin(np.linspace(0, 20, 250)) * 30) # Adds a wave trend
    noise = np.random.normal(0, 12, 250)
    units_sold = (base + noise).astype(int)
    df = pd.DataFrame({'units_sold': units_sold}, index=dates)
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, parse_dates=['date'])
        df.set_index('date', inplace=True)
    else:
        st.info("Please upload a CSV file in the sidebar to begin.")
        st.stop()

# ==========================================
# FEATURE ENGINEERING & MODELING LAYER
# ==========================================
# Feature 1: 7-Day Trend
df['moving_avg_7d'] = df['units_sold'].rolling(window=7, min_periods=1).mean()

# Split data into train/test to meet the "Error Analysis" requirement
train_size = int(len(df) * 0.85)
train, test = df.iloc[:train_size], df.iloc[train_size:]

# Train the time-series model
model = ExponentialSmoothing(train['units_sold'], trend='add', seasonal=None)
fitted_model = model.fit()

# Evaluate model performance against the validation set
test_predictions = fitted_model.forecast(steps=len(test))
mae = mean_absolute_error(test['units_sold'], test_predictions)
rmse = np.sqrt(mean_squared_error(test['units_sold'], test_predictions))

# Generate final future forecast
final_model = ExponentialSmoothing(df['units_sold'], trend='add', seasonal=None).fit()
future_forecast = final_model.forecast(steps=forecast_horizon)
future_dates = pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=forecast_horizon)
forecast_df = pd.DataFrame({'forecast': future_forecast}, index=future_dates)

# ==========================================
# MAIN INTERFACE DISPLAY LAYOUT
# ==========================================

# Tab Layout to organize information professionally
tab1, tab2, tab3 = st.tabs(["📊 Forecast Visualization", "⚙️ Engineered Features", "📉 Model Error Analysis"])

with tab1:
    st.subheader("Future Demand Tracking")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(df.index, df['units_sold'], label='Historical Actuals', color='#2b5c8f')
    ax.plot(forecast_df.index, forecast_df['forecast'], label=f'{forecast_horizon}-Day Forecast', color='#e056fd', linewidth=3)
    ax.set_ylabel("Units")
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.5)
    st.pyplot(fig)

with tab2:
    st.subheader("Extracted SQL-Ready Features")
    st.write("Below are the time-series transformations used for model feature inputs:")
    st.dataframe(df[['units_sold', 'moving_avg_7d']].tail(10), use_container_width=True)

with tab3:
    st.subheader("Model Validation & Metrics")
    st.write("Performance evaluation metrics against historical test partitions:")
    
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown(f"<div class='metric-box'><b>Mean Absolute Error (MAE):</b><br><h3>{mae:.2f} units</h3></div>", unsafe_allow_html=True)
    with col_m2:
        st.markdown(f"<div class='metric-box'><b>Root Mean Squared Error (RMSE):</b><br><h3>{rmse:.2f} units</h3></div>", unsafe_allow_html=True)
        
    st.caption("Lower error values indicate higher model precision against unexpected demand spikes.")