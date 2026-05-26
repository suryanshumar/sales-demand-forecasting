# Sales & Demand Forecasting for Businesses
## 🚀 [Click Here to View the Live Interactive App](https://sales-demand-forecasting-iw8g5cmno2zsjiw98stw3l.streamlit.app/)


An end-to-end predictive analytics pipeline designed to help businesses anticipate supply chain needs and customer demand. This project features an interactive **Streamlit** dashboard, feature engineering pipelines, an **Exponential Smoothing (Holt's Linear Trend)** forecasting model, and built-in regression error metrics.

---

## 🛠️ System Architecture & Workflow

The pipeline moves data sequentially through four distinct layers to ensure reliability, mathematical precision, and an accessible presentation:

1. **Data Storage Layer:** Backed by an optimized relational schema (`schema.sql`) built in SQLite to handle time-series transactions cleanly.
2. **Feature Engineering Pipeline:** Smooths raw demand fluctuations by generating a rolling 7-Day Moving Average to isolate genuine underlying sales trends from sudden daily anomalies.
3. **Mathematical Forecasting Model:** Utilizes a Time-Series Exponential Smoothing algorithm (Holt's Linear Model) that separates baseline volume (Level) from growth velocity (Trend) while dynamically favoring recent trends.
4. **Interactive UI Layer:** A stylized Streamlit graphical interface utilizing side-panel inputs and modular tab sections for scannable data analysis.

---

## 🕹️ Application Layout & Features

Unlike standard cookie-cutter layouts, this system splits analytical operations into standalone, focus-driven workspaces using a **Tabbed Design**:

* **📊 Forecast Visualization Tab:** Displays historical sales trends side-by-side with a dynamic, user-controlled future forecast horizon graph.
* **⚙️ Engineered Features Tab:** Exposes the raw data matrix alongside the real-time generated rolling analytics values.
* **📉 Model Error Analysis Tab:** Displays performance tracking statistics directly calculated against validation data splits.

---

## 📊 Performance & Validation Metrics

To guarantee prediction dependability, the statistical model evaluates its own performance on an unseen validation set using two primary industry benchmarks:

* **Mean Absolute Error (MAE):** Quantifies the average unit offset expected from daily operational benchmarks.
* **Root Mean Squared Error (RMSE):** Strongly penalizes unexpected extreme outliers to measure model reliability during abrupt shifts in demand.

---

## 💻 How to Run This Project Locally

### 1. Install Dependencies
Make sure you have your virtual environment activated, then install the required core computing packages:
```bash
pip install -r requirements.txt
