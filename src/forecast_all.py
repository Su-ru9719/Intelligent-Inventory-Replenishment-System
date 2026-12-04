# Import the Pandas library
import pandas as pd

# Load the cleaned dataset
df = pd.read_csv("data/processed/cleaned_sales.csv", parse_dates=["date"])

# Arrange records by store, product and date
df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)

# Extract the month number
df["month"] = df["date"].dt.month

# Extract the weekday number
df["day_of_week"] = df["date"].dt.dayofweek

# Extract the year
df["year"] = df["date"].dt.year

# Group sales separately for each store-product combination
grouped_sales = df.groupby(["store", "item"])["sales"]

# Retrieve the previous day's sales within each group
df["lag_1"] = grouped_sales.shift(1)

# Retrieve sales from seven days earlier within each group
df["lag_7"] = grouped_sales.shift(7)

# Retrieve sales from fourteen days earlier within each group
df["lag_14"] = grouped_sales.shift(14)

# Display the prepared dataset
print(df.head(20))

# Display the dimensions of the dataset
print("Dataset dimensions:", df.shape)

# Import the Random Forest regression algorithm
from sklearn.ensemble import RandomForestRegressor

# Import the MAE evaluation function
from sklearn.metrics import mean_absolute_error

# Define the eight input features
features = ["store", "item", "month", "day_of_week",
            "year", "lag_1", "lag_7", "lag_14"]

# Remove records containing missing feature values
model_data = df.dropna(subset=features).copy()

# Select historical data from 2013 to 2016 for training
train_data = model_data[model_data["year"] < 2017]

# Select 2017 data for evaluation
test_data = model_data[model_data["year"] == 2017]

# Define the training inputs
X_train = train_data[features]

# Define the training targets
y_train = train_data["sales"]

# Define the evaluation inputs
X_test = test_data[features]

# Define the actual evaluation sales
y_test = test_data["sales"]

# Create a Random Forest model with controlled complexity
model = RandomForestRegressor(
    n_estimators=50,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

# Display the training status
print("Training full-scale forecasting model...")

# Train the model
model.fit(X_train, y_train)

# Generate sales predictions
predictions = model.predict(X_test)

# Calculate the mean absolute error
mae = mean_absolute_error(y_test, predictions)

# Display the final results
print("Training records:", len(train_data))
print("Evaluation records:", len(test_data))
print("Full-scale Random Forest MAE:", round(mae, 2))

# Calculate the 7-day moving average separately for each store-product combination
df["forecast_7day"] = grouped_sales.transform(
    lambda x: x.shift(1).rolling(window=7).mean()
)

# Calculate the 14-day moving average separately for each combination
df["forecast_14day"] = grouped_sales.transform(
    lambda x: x.shift(1).rolling(window=14).mean()
)

# Generate the seasonal naive forecast using sales from seven days earlier
df["forecast_seasonal"] = grouped_sales.shift(7)

# Select the same evaluation period used by Random Forest
comparison_data = df.loc[test_data.index].copy()

# Calculate MAE for the 7-day moving average
mae_7 = mean_absolute_error(
    comparison_data["sales"], comparison_data["forecast_7day"]
)

# Calculate MAE for the 14-day moving average
mae_14 = mean_absolute_error(
    comparison_data["sales"], comparison_data["forecast_14day"]
)

# Calculate MAE for the seasonal naive forecast
mae_seasonal = mean_absolute_error(
    comparison_data["sales"], comparison_data["forecast_seasonal"]
)

# Display the final comparison results
print("\nFull-scale Model Comparison")
print("7-day Moving Average MAE:", round(mae_7, 2))
print("14-day Moving Average MAE:", round(mae_14, 2))
print("Seasonal Naive MAE:", round(mae_seasonal, 2))
print("Random Forest MAE:", round(mae, 2))

# Import the library used to save and load trained models
import joblib

# Import the library used to interact with folders
import os

# Create a folder for storing trained models
os.makedirs("models", exist_ok=True)

# Save the trained Random Forest model
joblib.dump(model, "models/random_forest_model.pkl")

# Create a separate DataFrame containing evaluation results
results = test_data[["date", "store", "item", "sales"]].copy()

# Add the predicted sales to the results
results["predicted_sales"] = predictions

# Calculate the forecasting error
results["forecast_error"] = results["sales"] - results["predicted_sales"]

# Save the forecasting results
results.to_csv("data/processed/forecast_results.csv", index=False)

# Display confirmation messages
print("Forecasting model saved successfully!")
print("Forecasting results saved successfully!")