# Import the Pandas library
import pandas as pd

# Load the cleaned dataset and interpret the date column as datetime
df = pd.read_csv("data/processed/cleaned_sales.csv", parse_dates=["date"])

# Calculate the total sales across all stores and products
total_sales = df["sales"].sum()

# Display the total sales
print("Total sales:", total_sales)

# Group records by store and calculate total sales for each store
store_sales = df.groupby("store")["sales"].sum()

# Display total sales by store in descending order
print(store_sales.sort_values(ascending=False))

# Group records by item and calculate total sales for each product
item_sales = df.groupby("item")["sales"].sum()

# Display the five products with the highest sales
print(item_sales.sort_values(ascending=False).head(5))


# Import the plotting module from Matplotlib
import matplotlib.pyplot as plt

# Group sales records by month and calculate total monthly sales
monthly_sales = df.groupby(df["date"].dt.to_period("M"))["sales"].sum()

# Display the monthly sales totals
print(monthly_sales)

# Convert the monthly periods into datetime values for plotting
monthly_sales.index = monthly_sales.index.to_timestamp()

# Create a figure with a width of 12 and height of 5 inches
plt.figure(figsize=(12, 5))

# Create a line graph of monthly sales
plt.plot(monthly_sales.index, monthly_sales.values)

# Add a title to the graph
plt.title("Monthly Sales Trend (2013-2017)")

# Label the horizontal axis
plt.xlabel("Month")

# Label the vertical axis
plt.ylabel("Total Sales")

# Display grid lines
plt.grid(True)

# Adjust the graph layout
plt.tight_layout()

# Save the graph inside the reports folder
plt.savefig("reports/monthly_sales.png")

# Display the graph
plt.show()

# Extract the weekday name from each date
df["weekday"] = df["date"].dt.day_name()

# Calculate average daily sales per store-product record for each weekday
weekday_sales = df.groupby("weekday")["sales"].mean()

# Arrange weekdays in their natural order
weekday_sales = weekday_sales.reindex([
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
])

# Display average sales by weekday
print(weekday_sales)

# Create a figure
plt.figure(figsize=(10, 5))

# Create a bar graph
plt.bar(weekday_sales.index, weekday_sales.values)

# Add a graph title
plt.title("Average Sales by Day of the Week")

# Label the horizontal axis
plt.xlabel("Day of the Week")

# Label the vertical axis
plt.ylabel("Average Units Sold per Store-Product")

# Adjust the graph layout
plt.tight_layout()

# Save the graph
plt.savefig("reports/weekday_sales.png")

# Display the graph
plt.show()