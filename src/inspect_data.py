#Before analysing or modifying any dataset, we must first understand its contents, structure and quality. 
# This process is called data inspection, that's  why the title is inspect_data.py 


import pandas as pd 
# import  |	Bring a library into our program
# pandas  |	The library we want to use
# as	  | Assign an alternative name
# pd	  | Short name for Pandas

df = pd.read_csv("data/raw/train.csv")
# df	               | Variable that will store our data
# =	                   | Assign the result to the variable
# pd	               | Refers to the Pandas library
# read_csv()	       | Function used to read a CSV file
# "data/raw/train.csv" |Location of our dataset

print(df.head())
# print()	| Displays the result in the terminal
# df	    | Our DataFrame
# head()	| Retrieves the first five rows by default

# A DataFrame is a two-dimensional data structure that stores data in rows and columns, similar to an Excel table.

# check the dataset dimensions 
# Display the total number of rows and columns
print(df.shape)
#shape is an attribute of a DataFrame that provides its dimensions.

# Display the names of all columns in the dataset
print(df.columns)

# Display column names, data types, non-null counts and memory usage
df.info()
# Information	  | Meaning
# Column	      | Name of the column
# Non-Null Count  | Number of entries that are not missing
# Dtype	          | Type of data stored
# Memory Usage	  | Amount of RAM occupied by the DataFrame

# Display the number of missing values in each column
print(df.isnull().sum())

# Display the total number of duplicate rows in the dataset
print(df.duplicated().sum())

# Display the statistical summary of numerical columns
print(df.describe())