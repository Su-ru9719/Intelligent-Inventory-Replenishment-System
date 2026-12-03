# Import the Pandas library
import pandas as pd

# Load the original dataset into a DataFrame
df = pd.read_csv("data/raw/train.csv")

# Convert the date column into a datetime data type
df["date"] = pd.to_datetime(df["date"])

# Display the updated data types of all columns
print(df.dtypes)

# Check the number of negative sales records
print("Negative sales:", (df["sales"] < 0).sum())

# Check the number of records with zero sales
print("Zero sales:", (df["sales"] == 0).sum())

# Check for repeated date-store-item combinations
print("Duplicate combinations:", df.duplicated(subset=["date", "store", "item"]).sum())

# Display the number of unique stores
print("Unique stores:", df["store"].nunique())

# Display the number of unique products
print("Unique products:", df["item"].nunique())

# Display the earliest date in the dataset
print("Start date:", df["date"].min())

# Display the latest date in the dataset
print("End date:", df["date"].max())

# Calculate the total number of days in the historical period
total_days = (df["date"].max() - df["date"].min()).days + 1

# Calculate the expected number of sales records
expected_records = total_days * df["store"].nunique() * df["item"].nunique()

# Display the total number of days
print("Total days:", total_days)

# Display the expected number of records
print("Expected records:", expected_records)

# Display the actual number of records
print("Actual records:", len(df))

# Calculate the number of missing records
print("Missing records:", expected_records - len(df))

# Sort the dataset by store, item and date
df = df.sort_values(by=["store", "item", "date"])

# Reset the row index after sorting
df = df.reset_index(drop=True)

# Save the cleaned dataset as a new CSV file
df.to_csv("data/processed/cleaned_sales.csv", index=False)

# Display a confirmation message
print("Cleaned dataset saved successfully!")