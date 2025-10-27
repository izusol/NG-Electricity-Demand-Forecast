# Nigerian Electricity Demand Forecaster

## Overview

This project focuses on forecasting hourly electricity demand based on historical consumption data from commercial and industrial sites across Nigeria. The primary challenge identified in the raw data was its high volatility and extreme, brief spikes, making direct forecasting unreliable.

The core solution involved **resampling the high-frequency raw data into hourly averages**. This crucial step smoothed out the noise and revealed clear, predictable patterns (daily, weekly, and yearly).

This repository contains the analysis and a trained **aggregated model** (`electricity_forecaster_gencos.joblib`) that forecasts the *average* hourly load across all monitored Distribution Companies (DisCos). This system-wide forecast is particularly useful for entities involved in generation (GenCos) or transmission (TCN).

---

## Data

* **Source:** `https://huggingface.co/datasets/electricsheepafrica/nigerian_energy_and_utilities_commercial_industrial_consumption`
* **Content:** Contains timestamped readings of active power (kW), reactive power (kVAR), voltage (V), current (A), power factor (PF), and energy (kWh) from various commercial and industrial sites. Includes metadata like `site_id`, `site_type`, `disco`, and `feeder_id`.
* **Time Period:** Covers the year 2024.
* **Key Column Used:** `active_power_kw`

---

## Methodology

1.  **Data Loading & Initial Exploration:**
    * Loaded the raw CSV data.
    * Converted the `timestamp` column to datetime objects and set it as the DataFrame index.
    * Initial plots revealed extremely high volatility and spikes in the raw `active_power_kw` data, with a significant difference between the mean and median values.

2.  **Data Cleaning - Resampling:**
    * Resampled the `active_power_kw` data to **hourly averages** using `df['active_power_kw'].resample('h').mean()`. This created a much cleaner, more stable time series (`df_hourly`) suitable for modeling.

3.  **Exploratory Data Analysis (EDA) on Hourly Data:**
    * Analysis of the hourly data revealed distinct patterns:
        * **Daily Cycle:** A bimodal (dual-peak) pattern with a morning peak (~10 AM) and a higher evening peak (~7 PM).
        * **Weekly Cycle:** A characteristic "W" pattern with the highest consumption on Monday, a trough on Wednesday, and a surge on Sunday.
        * **Yearly Cycle:** Clear seasonal trends, including a mid-summer peak (July-Aug), a sharp trough in September, and a significant surge at the year-end.

4.  **Feature Engineering:**
    * Created features from the hourly data's datetime index to capture the discovered patterns:
        * **Time-Based:** `hour`, `day_of_week`, `month`, `day_of_year`, `year`.
        * **Lag Features:** `lag_1_hour`, `lag_24_hour` (same hour yesterday), `lag_1_week` (same hour last week).
        * **Rolling Window:** `rolling_mean_3h` (average of the previous 3 hours).

5.  **Modeling:**
    * Split the feature-engineered hourly data into training and testing sets (using the last 3 months for testing).
    * Trained an **XGBoost Regressor** model on the training data.
    * Used early stopping based on performance on the test set to prevent overfitting.

---

## Results

* The XGBoost model successfully learned the complex daily, weekly, and yearly patterns present in the aggregated hourly data.
* **Performance:** The model achieved a Mean Absolute Error (MAE) of **36.61 kW** on the test set.
* **Visualizations:**
    * The **Prediction vs. Actual** plot shows the model accurately captures the timing and shape of the hourly load fluctuations on unseen data.
    * The **Feature Importance** plot confirms that lag features (`lag_1_hour`, `lag_1_week`, `lag_24_hour`) and time-based features (`day_of_year`, `day_of_week`) were crucial for the model's accuracy.
    * The **Future Forecast** plot demonstrates the model's ability to project the learned patterns forward in time.

---

## Usage

1.  **Load the Model:** The trained aggregated model is saved as `electricity_forecaster_gencos.joblib`. You can load it using `joblib.load()`.
2.  **Prepare Input Data:** To make a forecast, you need the most recent historical hourly data (at least the last 168 hours / 7 days) to generate the necessary lag and rolling features.
3.  **Create Features:** Use the `create_hourly_features` function on your historical data.
4.  **Run Autoregressive Forecast:** Implement a loop to predict one hour at a time, adding the prediction back into the dataset to calculate features for the next hour (see notebook/script for the implementation).

---

## Future Work

* **DisCo-Specific Models:** Train separate models for each Distribution Company (DisCo) using the `disco` column to provide more granular forecasts. *(Models for this were trained but omitted from this specific README scope)*.
* **Add External Features:** Incorporate weather data (temperature, humidity) and public holiday information, which are known drivers of electricity demand, potentially improving accuracy, especially for peak prediction.
* **Hyperparameter Tuning:** Use techniques like GridSearchCV or Optuna to systematically find the optimal XGBoost parameters.
* **Web Application:** Develop a simple web application (e.g., using Streamlit) to allow users to interact with the model and generate forecasts easily.
