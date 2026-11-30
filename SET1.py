SET 1 – PRACTICAL EXAM TEACHING GUIDE
Data Preparation and Exploratory Data Analysis | Practical 1 & Practical 2
Step-by-step explanation, real dataset, complete Python code, outputs, journal results and viva

 Before you start
This guide teaches Set 1 in the same order you should perform it in your practical exam. Finish Practical 1 first because Practical 2 uses the cleaned CSV created by Practical 1.
1. Create your working folders
PBL_Practical_Exam/
│
├── datasets/
├── outputs/
└── Set_1/
2. Install required Python libraries
Open VS Code, open the PBL_Practical_Exam folder, select Terminal → New Terminal, then run:
pip install pandas numpy matplotlib seaborn
Install these libraries once. Pandas loads and cleans tables, NumPy supports numerical operations, Matplotlib and Seaborn create graphs.
3. Download the real dataset
Dataset: Customer Shopping Trends Dataset (Kaggle)
Direct dataset page: https://www.kaggle.com/datasets/iamsouravbanerjee/customer-shopping-trends-dataset
1.	Open the Kaggle dataset page. Sign in if Kaggle asks you to.
2.	Click Download and extract the downloaded ZIP file.
3.	Find the CSV file inside the extracted folder.
4.	Rename the CSV file to shopping_trends.csv.
5.	Move it into PBL_Practical_Exam/datasets/.
Your file path must be: datasets/shopping_trends.csv
This dataset includes fields such as Age, Gender, Category, Purchase Amount (USD), Location and other shopping details. If the downloaded file has different column names, inspect df.columns and update the code to match them.

 PRACTICAL 1 – DATA CLEANING AND PREPARATION
Aim: To clean a retail dataset using Pandas and NumPy by inspecting its structure, handling missing values and duplicate rows, correcting inconsistent categories, identifying outliers and saving the cleaned dataset.
Step 1 – Understand what you need to do
•	Load the shopping CSV file.
•	Inspect the first rows, data types and summary statistics.
•	Find missing values and duplicate rows.
•	Remove duplicates and fill missing values.
•	Standardize text categories.
•	Detect purchase amount outliers using IQR and cap them.
•	Save the cleaned data as outputs/cleaned_retail_data.csv.
Step 2 – Create the Python file
Inside the Set_1 folder, create a file named Q1_Data_Cleaning.py.
Your file path: Set_1/Q1_Data_Cleaning.py
Step 3 – Complete Python code
# PRACTICAL 1: DATA CLEANING AND PREPARATION
 
import pandas as pd
import numpy as np
import os
 
# Create output folder if it does not exist
os.makedirs("outputs", exist_ok=True)
 
# 1. Load the dataset
df = pd.read_csv("datasets/shopping_trends.csv")
 
# 2. Display the original dataset
print("\nORIGINAL DATASET")
print(df.head())
 
# 3. Inspect dataset structure and summary
print("\nDATASET INFORMATION")
df.info()
 
print("\nSUMMARY STATISTICS")
print(df.describe(include="all"))
 
# 4. Check missing values
print("\nMISSING VALUES BEFORE CLEANING")
print(df.isnull().sum())
 
# 5. Check and remove duplicate rows
print("\nDUPLICATE ROWS:", df.duplicated().sum())
df = df.drop_duplicates().copy()
 
# 6. Fill missing numerical values using median
numeric_columns = df.select_dtypes(include="number").columns
for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())
 
# 7. Fill missing categorical values using mode
categorical_columns = df.select_dtypes(include="object").columns
for col in categorical_columns:
    if df[col].isnull().any() and not df[col].mode().empty:
        df[col] = df[col].fillna(df[col].mode()[0])
 
# 8. Standardize categorical text
for col in categorical_columns:
    df[col] = df[col].astype(str).str.strip().str.title()
 
# 9. Detect purchase amount outliers using IQR
purchase_col = "Purchase Amount (USD)"
 
Q1 = df[purchase_col].quantile(0.25)
Q3 = df[purchase_col].quantile(0.75)
IQR = Q3 - Q1
 
lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR
 
outliers = df[
    (df[purchase_col] < lower_limit) |
    (df[purchase_col] > upper_limit)
]
 
print("\nNUMBER OF PURCHASE OUTLIERS:", len(outliers))
print(outliers[[purchase_col]].head())
 
# 10. Cap outliers at IQR limits
df[purchase_col] = df[purchase_col].clip(
    lower=lower_limit,
    upper=upper_limit
)
 
# 11. Display cleaned data and verify
print("\nCLEANED DATASET")
print(df.head())
 
print("\nMISSING VALUES AFTER CLEANING")
print(df.isnull().sum())
 
print("\nDUPLICATES AFTER CLEANING")
print(df.duplicated().sum())
 
# 12. Save cleaned dataset
df.to_csv("outputs/cleaned_retail_data.csv", index=False)
 
print("\nCleaned dataset saved successfully!")
print("File: outputs/cleaned_retail_data.csv")

Step 4 – Run the program
Make sure the VS Code terminal is open at the PBL_Practical_Exam main folder. Run:
python Set_1/Q1_Data_Cleaning.py
If your computer uses the python3 command, run: python3 Set_1/Q1_Data_Cleaning.py
Step 5 – Understand the important code
Code	Meaning
pd.read_csv()	Loads the CSV dataset into a Pandas DataFrame.
df.head()	Displays the first five rows.
df.info()	Shows column names, data types and non-null counts.
df.describe()	Calculates summary statistics.
df.isnull().sum()	Counts missing values in each column.
df.drop_duplicates()	Removes repeated rows.
fillna()	Replaces missing values.
median()	Finds the middle numerical value.
mode()[0]	Finds the most frequent category.
quantile()	Calculates quartiles used in IQR.
clip()	Caps values at lower and upper limits.
to_csv()	Saves the cleaned DataFrame to a CSV file.
Step 6 – Expected output and file
The terminal should show the original data preview, data information, summary statistics, missing-value counts, duplicate count, outlier count and cleaned data preview. Exact counts depend on the downloaded CSV.
The program creates this file:
outputs/cleaned_retail_data.csv
Step 7 – Result to write in your practical journal
The retail shopping dataset was successfully cleaned using Pandas and NumPy. Missing values were handled, duplicate records were removed, categorical values were standardized, and purchase amount outliers were identified using the IQR method and capped. The cleaned dataset was saved as cleaned_retail_data.csv.
Step 8 – Viva questions
•	What is data cleaning? – The process of finding and correcting missing, duplicate or incorrect data.
•	What is a missing value? – A field where no value is recorded.
•	Why use median? – It is less affected by extreme values than the mean.
•	What is IQR? – Interquartile range, calculated as Q3 minus Q1.
•	What is a duplicate? – A repeated row or record.
•	What is Pandas? – A Python library for data manipulation and analysis.

 PRACTICAL 2 – EXPLORATORY DATA ANALYSIS (EDA)
Aim: To perform EDA on the cleaned retail dataset using descriptive statistics, univariate analysis and visualizations, study relationships between purchase amount, category and customer age, and identify at least five business insights.
Step 1 – Understand what you need to do
•	Load the cleaned CSV generated in Practical 1.
•	Calculate descriptive statistics for numerical columns.
•	Analyze at least two numerical and two categorical columns.
•	Create histograms, box plots, count plots and a correlation heatmap.
•	Study purchase amount by category and age versus purchase amount.
•	Write at least five insights based on actual results.
Step 2 – Create the Python file
Create Set_1/Q2_EDA.py. This program uses the cleaned CSV produced by Practical 1.
Step 3 – Complete Python code
# PRACTICAL 2: EXPLORATORY DATA ANALYSIS
 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
 
os.makedirs("outputs", exist_ok=True)
 
# 1. Load cleaned dataset from Practical 1
df = pd.read_csv("outputs/cleaned_retail_data.csv")
 
# 2. Descriptive statistics
print("\nDESCRIPTIVE STATISTICS")
print(df.describe())
 
# 3. Numerical univariate analysis
print("\nAGE STATISTICS")
print(df["Age"].describe())
 
print("\nPURCHASE AMOUNT STATISTICS")
print(df["Purchase Amount (USD)"].describe())
 
# 4. Categorical univariate analysis
print("\nCATEGORY COUNTS")
print(df["Category"].value_counts())
 
print("\nGENDER COUNTS")
print(df["Gender"].value_counts())
 
# 5. Histogram for age
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="Age", kde=True)
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("outputs/age_histogram.png")
plt.show()
 
# 6. Histogram for purchase amount
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="Purchase Amount (USD)", kde=True)
plt.title("Purchase Amount Distribution")
plt.tight_layout()
plt.savefig("outputs/purchase_histogram.png")
plt.show()
 
# 7. Box plot for purchase amount
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="Purchase Amount (USD)")
plt.title("Purchase Amount Box Plot")
plt.tight_layout()
plt.savefig("outputs/purchase_boxplot.png")
plt.show()
 
# 8. Count plot for product category
plt.figure(figsize=(8, 4))
sns.countplot(data=df, x="Category")
plt.title("Product Category Count")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("outputs/category_countplot.png")
plt.show()
 
# 9. Count plot for gender
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Gender")
plt.title("Customer Gender Count")
plt.tight_layout()
plt.savefig("outputs/gender_countplot.png")
plt.show()
 
# 10. Correlation heatmap
numeric_df = df.select_dtypes(include="number")
 
plt.figure(figsize=(9, 6))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.show()
 
# 11. Purchase amount by category
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="Category", y="Purchase Amount (USD)")
plt.title("Purchase Amount by Category")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("outputs/purchase_by_category.png")
plt.show()
 
# 12. Age versus purchase amount
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Age",
    y="Purchase Amount (USD)"
)
plt.title("Age vs Purchase Amount")
plt.tight_layout()
plt.savefig("outputs/age_vs_purchase.png")
plt.show()
 
# 13. Five business insights from actual data
category_average = df.groupby("Category")[
    "Purchase Amount (USD)"
].mean().sort_values(ascending=False)
 
print("\nFIVE BUSINESS INSIGHTS")
print("1. Category with highest average purchase:")
print(category_average.index[0], category_average.iloc[0])
 
print("2. Most common product category:")
print(df["Category"].mode()[0])
 
print("3. Average customer age:")
print(df["Age"].mean())
 
print("4. Average purchase amount:")
print(df["Purchase Amount (USD)"].mean())
 
print("5. Correlation between age and purchase amount:")
print(df["Age"].corr(df["Purchase Amount (USD)"]))
 
print("\nEDA COMPLETED SUCCESSFULLY!")
                
Step 4 – Run the program
Important: Practical 1 must be completed first because this program reads the cleaned CSV file.
python Set_1/Q1_Data_Cleaning.py
python Set_1/Q2_EDA.py
Step 5 – Understand the visualization functions
Function	Purpose
sns.histplot()	Shows the distribution of numerical data.
sns.boxplot()	Shows median, spread and potential outliers.
sns.countplot()	Shows the count of each category.
sns.heatmap()	Displays correlation values using colors.
sns.scatterplot()	Shows the relationship between two numerical variables.
groupby()	Groups rows by a category.
value_counts()	Counts how often each category occurs.
corr()	Calculates correlation between numerical columns.
Step 6 – Expected output files
outputs/
├── cleaned_retail_data.csv
├── age_histogram.png
├── purchase_histogram.png
├── purchase_boxplot.png
├── category_countplot.png
├── gender_countplot.png
├── correlation_heatmap.png
├── purchase_by_category.png
└── age_vs_purchase.png
Step 7 – How to write five business insights
Use the actual numbers printed by your program. Do not copy made-up values. Example sentence patterns:
•	The category with the highest average purchase amount is ______.
•	The most common product category is ______.
•	The average customer age in the dataset is ______ years.
•	The average purchase amount is ______ USD.
•	The correlation between age and purchase amount is ______, indicating a positive, negative or weak linear relationship.
Step 8 – Result to write in your practical journal
Exploratory Data Analysis was successfully performed on the cleaned retail dataset. Descriptive statistics and univariate analysis were carried out. Histograms, box plots, count plots, a correlation heatmap and relationship plots were generated. Five business insights were derived from the actual dataset.
Step 9 – Viva questions
•	What is EDA? – Exploratory Data Analysis is used to understand patterns, distributions and relationships in data.
•	What is a histogram? – A graph that shows the frequency distribution of numerical values.
•	What is a box plot? – A graph that summarizes the spread of data and highlights possible outliers.
•	What is a count plot? – A graph that displays the number of observations in each category.
•	What is correlation? – A measure of the strength and direction of a relationship between numerical variables.
•	What is univariate analysis? – Analysis of one variable at a time.

 SET 1 – FINAL CHECKLIST
☐ Downloaded and extracted the Customer Shopping Trends dataset.
☐ Saved shopping_trends.csv inside datasets/.
☐ Installed Pandas, NumPy, Matplotlib and Seaborn.
☐ Created outputs and Set_1 folders.
☐ Ran Practical 1 and checked cleaned_retail_data.csv.
☐ Ran Practical 2 and checked all generated graphs.
☐ Wrote both results in the practical journal.
☐ Reviewed the viva questions.
Important troubleshooting
•	FileNotFoundError: Check that the CSV is exactly named shopping_trends.csv and is inside datasets/.
•	KeyError for a column: Print df.columns and update the code to use the exact column name in your CSV.
•	ModuleNotFoundError: Run pip install pandas numpy matplotlib seaborn.
•	Q2 cannot find cleaned_retail_data.csv: Run Practical 1 successfully before Practical 2.
•	Plots do not appear: Check the PNG files in outputs/; the program saves them before calling plt.show().
