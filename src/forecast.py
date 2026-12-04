# Import the Pandas library
import pandas as pd

# Load the cleaned dataset
df = pd.read_csv("data/processed/cleaned_sales.csv", parse_dates=["date"])

# Select product 1 from store 1
product_data = df[(df["store"] == 1) & (df["item"] == 1)].copy()

# Sort the selected records chronologically
product_data = product_data.sort_values("date")

# Reset the row index
product_data = product_data.reset_index(drop=True)

# Display the first five records
print(product_data.head())

# Display the total number of selected records
print("Total records:", len(product_data))

# Calculate the average sales of the previous seven days
product_data["forecast_7day"] = product_data["sales"].shift(1).rolling(window=7).mean()

# Display the first fifteen records with actual and predicted sales
print(product_data[["date", "sales", "forecast_7day"]].head(15))

# Select records from 2017 that have valid forecasts
evaluation_data = product_data[product_data["date"].dt.year == 2017].dropna(subset=["forecast_7day"]).copy()

# Calculate the absolute difference between actual and predicted sales
evaluation_data["absolute_error"] = (evaluation_data["sales"] - evaluation_data["forecast_7day"]).abs()

# Calculate the mean absolute error
mae = evaluation_data["absolute_error"].mean()

# Display the number of evaluated records
print("Evaluation records:", len(evaluation_data))

# Display the forecasting error rounded to two decimal places
print("Mean Absolute Error:", round(mae, 2))

# Calculate the 14-day moving average forecast
product_data["forecast_14day"] = product_data["sales"].shift(1).rolling(window=14).mean()

# Predict sales using the actual sales from seven days earlier
product_data["forecast_seasonal"] = product_data["sales"].shift(7)

# Select 2017 records for a fair comparison
comparison_data = product_data[product_data["date"].dt.year == 2017].copy()

# Calculate MAE for the 7-day moving average
mae_7 = (comparison_data["sales"] - comparison_data["forecast_7day"]).abs().mean()

# Calculate MAE for the 14-day moving average
mae_14 = (comparison_data["sales"] - comparison_data["forecast_14day"]).abs().mean()

# Calculate MAE for the seasonal naive forecast
mae_seasonal = (comparison_data["sales"] - comparison_data["forecast_seasonal"]).abs().mean()

# Display the forecasting accuracy of each model
print("7-day Moving Average MAE:", round(mae_7, 2))
print("14-day Moving Average MAE:", round(mae_14, 2))
print("Seasonal Naive MAE:", round(mae_seasonal, 2))


# Extract the month number from each date
product_data["month"] = product_data["date"].dt.month

# Extract the weekday number from each date
product_data["day_of_week"] = product_data["date"].dt.dayofweek

# Extract the year from each date
product_data["year"] = product_data["date"].dt.year

# Retrieve the previous day's sales
product_data["lag_1"] = product_data["sales"].shift(1)

# Retrieve sales from seven days earlier
product_data["lag_7"] = product_data["sales"].shift(7)

# Retrieve sales from fourteen days earlier
product_data["lag_14"] = product_data["sales"].shift(14)

# Display the newly created features
print(product_data.head(20))

# Import the Random Forest regression algorithm
from sklearn.ensemble import RandomForestRegressor

# Import the MAE evaluation function
from sklearn.metrics import mean_absolute_error

# Define the input features for the model
features = ["month", "day_of_week", "year", "lag_1", "lag_7", "lag_14"]

# Remove records with missing feature values
model_data = product_data.dropna(subset=features).copy()

# Select 2013–2016 data for training
train_data = model_data[model_data["date"].dt.year < 2017]

# Select 2017 data for evaluation
test_data = model_data[model_data["date"].dt.year == 2017]

# Define training inputs
X_train = train_data[features]

# Define training targets
y_train = train_data["sales"]

# Define evaluation inputs
X_test = test_data[features]

# Define actual evaluation sales
y_test = test_data["sales"]

# Create a Random Forest model containing 100 decision trees
model = RandomForestRegressor(n_estimators=100, random_state=42)

# Train the model using historical data
model.fit(X_train, y_train)

# Generate sales predictions for the evaluation period
predictions = model.predict(X_test)

# Calculate the model's mean absolute error
mae_rf = mean_absolute_error(y_test, predictions)

# Display the number of training records
print("Training records:", len(train_data))

# Display the number of evaluation records
print("Evaluation records:", len(test_data))

# Display the Random Forest forecasting error
print("Random Forest MAE:", round(mae_rf, 2))

# Import the plotting module
import matplotlib.pyplot as plt

# Create a copy of the evaluation dataset
results = test_data.copy()

# Store the model predictions in a new column
results["predicted_sales"] = predictions

# Create a figure
plt.figure(figsize=(14, 6))

# Plot actual daily sales
plt.plot(results["date"], results["sales"], label="Actual Sales", alpha=0.7)

# Plot predicted daily sales
plt.plot(results["date"], results["predicted_sales"], label="Predicted Sales", alpha=0.8)

# Add a graph title
plt.title("Actual vs Predicted Sales - Store 1, Product 1")

# Label the horizontal axis
plt.xlabel("Date")

# Label the vertical axis
plt.ylabel("Daily Units Sold")

# Display the legend identifying both lines
plt.legend()

# Display grid lines
plt.grid(True)

# Adjust the graph layout
plt.tight_layout()

# Save the graph in the reports folder
plt.savefig("reports/forecast_comparison.png")

# Display the graph
plt.show()