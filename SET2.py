

SET 2
Feature Engineering &
Modeling Preparation
Step-by-step practical teaching guide


Goal: Understand every step, run the programs yourself, explain the output, and answer basic viva questions.

This guide follows the two Set 2 practical questions in your uploaded PBL question paper. It uses a small generated customer dataset with the exact fields needed for a repeatable practical: Age, City, Membership_Type, Annual_Income, and Total_Purchases.
Dataset note: The question paper allows a suitable public or sample dataset. This guide creates a clearly labelled SAMPLE dataset locally, so its columns match the question exactly. The records are synthetic practice data, not real customer records.


 1. Understand Set 2
Set 2 has two practicals:
•	Practical Question 1 – Feature Engineering: encode categorical variables, scale numerical features, create at least two derived features, select relevant features, display the transformed dataset, and explain each transformation.
•	Practical Question 2 – Train, Validation, and Test Preparation: separate X and y, create training/validation/test sets, use Pipeline or ColumnTransformer, demonstrate data leakage and prevention, and handle imbalanced target classes on training data.
2. Project folder setup
PBL_Practical_Exam/
│
├── datasets/
├── outputs/
├── Set_2/
│   ├── create_dataset.py
│   ├── practical_1_feature_engineering.py
│   └── practical_2_data_splitting.py
Open the PBL_Practical_Exam folder in VS Code. Create the folders and three Python files shown above.
3. Install the required libraries
python -m pip install pandas numpy matplotlib scikit-learn
What each library does:
•	Pandas – loads and manipulates tabular data.
•	NumPy – numerical operations.
•	Matplotlib – plots and charts.
•	Scikit-learn – preprocessing, feature selection, splitting, pipelines, and machine learning.
4. Create the sample customer dataset
First create a file named create_dataset.py inside Set_2. This program generates 500 sample customer rows and saves them in datasets/customer_data.csv.
import numpy as np
import pandas as pd
from pathlib import Path
 
np.random.seed(42)
 
n = 500
age = np.random.randint(18, 66, n)
cities = np.random.choice(
    ["Nashik", "Pune", "Mumbai", "Nagpur", "Thane"],
    size=n,
    p=[0.20, 0.25, 0.25, 0.15, 0.15]
)
membership = np.random.choice(
    ["Bronze", "Silver", "Gold"],
    size=n,
    p=[0.60, 0.28, 0.12]
)
annual_income = np.random.randint(180000, 1800000, n)
 
# Create a purchase count influenced slightly by income and membership.
membership_bonus = pd.Series(membership).map(
    {"Bronze": 0, "Silver": 5, "Gold": 10}
).to_numpy()
 
total_purchases = (
    np.random.poisson(12, n)
    + (annual_income / 250000).astype(int)
    + membership_bonus
)
total_purchases = np.maximum(total_purchases, 1)
 
df = pd.DataFrame({
    "Age": age,
    "City": cities,
    "Membership_Type": membership,
    "Annual_Income": annual_income,
    "Total_Purchases": total_purchases
})
 
Path("datasets").mkdir(exist_ok=True)
df.to_csv("datasets/customer_data.csv", index=False)
 
print("Dataset created successfully!")
print(df.head())
print("\nDataset shape:", df.shape)
Run it
python Set_2/create_dataset.py
Expected result: a CSV file at datasets/customer_data.csv with 500 rows and five original columns. If you run the command from inside the Set_2 folder, adjust the path or run it from the main project folder as shown.
Important: Run commands from the PBL_Practical_Exam main folder. This keeps the relative paths in the programs consistent.


 PRACTICAL QUESTION 1 – FEATURE ENGINEERING
Question requirement: encode categorical variables, scale suitable numerical features, create at least two derived features, select relevant features, display the transformed dataset, and explain each transformation.
5. Understand the concepts first
A. Categorical encoding
Machine learning algorithms generally need numerical input. City and Membership_Type contain text, so we convert them into numbers.
•	One-Hot Encoding: creates separate 0/1 columns for categories. Example: City_Nashik = 1 means the customer is from Nashik.
•	Ordinal Encoding: assigns ordered numbers when categories have a genuine order. Membership levels Bronze, Silver, Gold can be represented as 0, 1, 2.
B. Feature scaling
Scaling puts numerical columns on comparable ranges. Annual income may be hundreds of thousands while age is below 100. StandardScaler transforms a value using (value − mean) / standard deviation.
C. Derived features
A derived feature is a new column calculated from existing columns. This guide creates Age_Group and Income_Per_Purchase.
•	Age_Group: groups ages into Young, Adult, and Senior.
•	Income_Per_Purchase: annual income divided by total purchases. This is a simple practice indicator, not a literal transaction value.
D. Feature selection
Feature selection chooses useful input columns and removes less useful or redundant ones. Here, SelectKBest with mutual information ranks features for predicting Total_Purchases. The target itself must never be included as an input feature.
6. Practical 1 – complete code
Create practical_1_feature_engineering.py and enter the full code below.
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.pipeline import Pipeline
 
# 1. Load data
df = pd.read_csv("datasets/customer_data.csv")
print("First five rows:")
print(df.head())
print("\nData information:")
print(df.info())
 
# 2. Create two meaningful derived features
df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[17, 30, 50, 100],
    labels=["Young", "Adult", "Senior"]
)
 
df["Income_Per_Purchase"] = (
    df["Annual_Income"] / df["Total_Purchases"]
)
 
# 3. Select input features and target
# Total_Purchases is the target, so it is NOT placed inside X.
X = df[
    ["Age", "City", "Membership_Type",
     "Annual_Income", "Age_Group", "Income_Per_Purchase"]
]
y = df["Total_Purchases"]
 
# 4. Identify numerical and categorical columns
numeric_features = [
    "Age", "Annual_Income", "Income_Per_Purchase"
]
categorical_features = [
    "City", "Membership_Type", "Age_Group"
]
 
# 5. Build preprocessing using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)
 
# 6. Transform the data
X_transformed = preprocessor.fit_transform(X)
 
# Convert transformed array into a readable DataFrame
feature_names = preprocessor.get_feature_names_out()
transformed_df = pd.DataFrame(
    X_transformed,
    columns=feature_names
)
 
print("\nTransformed dataset:")
print(transformed_df.head())
print("\nTransformed shape:", transformed_df.shape)
 
# 7. Select relevant features
selector = SelectKBest(
    score_func=mutual_info_regression,
    k=min(5, transformed_df.shape[1])
)
selected_array = selector.fit_transform(transformed_df, y)
selected_names = transformed_df.columns[selector.get_support()]
 
selected_df = pd.DataFrame(
    selected_array,
    columns=selected_names
)
 
print("\nSelected features:")
print(list(selected_names))
print("\nSelected dataset:")
print(selected_df.head())
 
# 8. Save outputs
transformed_df.to_csv(
    "outputs/set2_transformed_features.csv", index=False
)
selected_df.to_csv(
    "outputs/set2_selected_features.csv", index=False
)
 
print("\nFeature engineering completed!")


7. Explain the practical 1 code line by line
pd.read_csv() – Loads the customer CSV file into a DataFrame.
pd.cut() – Converts numerical age values into meaningful age groups.
Income_Per_Purchase – Creates a new numerical feature by dividing annual income by purchase count.
X and y – X contains independent/input features. y contains the value we want to predict, Total_Purchases.
ColumnTransformer – Applies different preprocessing to different column groups.
StandardScaler() – Scales numerical columns so their magnitudes are comparable.
OneHotEncoder() – Converts text categories into binary numerical columns.
get_feature_names_out() – Gets the names created by the preprocessing transformer.
SelectKBest() – Keeps the five highest-scoring features according to mutual information.
to_csv() – Saves the transformed and selected data for inspection.
8. Run Practical 1
python Set_2/practical_1_feature_engineering.py
Check these output files:
•	outputs/set2_transformed_features.csv – all encoded and scaled input features.
•	outputs/set2_selected_features.csv – the five selected features.
9. What to write in the practical journal
Aim: To perform feature engineering on customer data by encoding categorical variables, scaling numerical features, creating derived features, and selecting relevant features.
Result: The categorical columns were encoded, numerical columns were standardized, two derived features were created, and relevant features were selected using mutual information. The transformed datasets were saved as CSV files.
10. Practical 1 viva questions
Q. What is feature engineering? Ans. Creating or transforming input variables to make them more useful for machine learning.
Q. Why do we encode categorical data? Ans. To convert text categories into numerical form.
Q. What is One-Hot Encoding? Ans. It creates separate binary columns for each category.
Q. What is feature scaling? Ans. It brings numerical features to a comparable scale.
Q. What is StandardScaler? Ans. It standardizes data using mean and standard deviation.
Q. What is a derived feature? Ans. A new feature calculated from existing features.
Q. What is feature selection? Ans. Choosing the most useful input features.
Q. Why should the target not be in X? Ans. Because the model must predict the target, not receive the answer as an input.

 PRACTICAL QUESTION 2 – TRAIN, VALIDATION, AND TEST PREPARATION
Question requirement: separate independent features and target, split into training/validation/test sets, use Pipeline or ColumnTransformer, demonstrate data leakage and prevention, and handle class imbalance on training data.
11. Understand the concepts first
A. Independent features and target
X contains the columns used to make a prediction. y contains the answer the model learns to predict. In this practical, Membership_Type is the target and all other customer columns are input features.
B. Three dataset splits
•	Training set – used to fit the model.
•	Validation set – used to compare/tune model choices.
•	Test set – kept separate until final evaluation.
This guide uses 70% training, 15% validation, and 15% testing.
C. Data leakage
Data leakage happens when information from validation/test data influences training. Example: fitting a scaler on the entire dataset before splitting. The scaler learns information from data that should have remained unseen.
Prevention: split the data first, then put preprocessing inside a Pipeline. The pipeline learns scaling and encoding only from the training data when fit() is called.
D. Class imbalance
Class imbalance means one target class has many more rows than another. This guide uses random oversampling on the training set only. It duplicates minority-class training rows until class counts match. Validation and test sets are not oversampled.
12. Practical 2 – complete code
Create practical_2_data_splitting.py. This example predicts Membership_Type (Bronze, Silver, or Gold).

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils import resample
 
# 1. Load the dataset
df = pd.read_csv("datasets/customer_data.csv")
print("Dataset preview:")
print(df.head())
 
# 2. Separate independent features (X) and target (y)
X = df[["Age", "City", "Annual_Income", "Total_Purchases"]]
y = df["Membership_Type"]
 
# 3. Split: 70% train, 15% validation, 15% test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
 
X_valid, X_test, y_valid, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50,
    random_state=42, stratify=y_temp
)
 
print("\nSplit sizes:")
print("Train:", len(X_train))
print("Validation:", len(X_valid))
print("Test:", len(X_test))
 
# 4. Demonstrate leakage (BAD example – do not use for training)
bad_scaler = StandardScaler()
bad_scaler.fit(X[["Age", "Annual_Income", "Total_Purchases"]])
print("\nBAD example: scaler learned from the FULL dataset.")
print("This includes validation and test information.")
 
# 5. Show correct approach: fit preprocessing only inside a Pipeline
numeric_features = ["Age", "Annual_Income", "Total_Purchases"]
categorical_features = ["City"]
 
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
 
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
 
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])
 
# 6. Oversample ONLY the training data
train_data = X_train.copy()
train_data["Membership_Type"] = y_train.values
 
print("\nTraining class distribution BEFORE oversampling:")
print(train_data["Membership_Type"].value_counts())
 
majority_count = train_data["Membership_Type"].value_counts().max()
balanced_parts = []
 
for class_name, group in train_data.groupby("Membership_Type"):
    balanced_group = resample(
        group,
        replace=True,
        n_samples=majority_count,
        random_state=42
    )
    balanced_parts.append(balanced_group)
 
balanced_train = pd.concat(balanced_parts).sample(
    frac=1, random_state=42
)
 
X_train_balanced = balanced_train.drop(
    columns=["Membership_Type"]
)
y_train_balanced = balanced_train["Membership_Type"]
 
print("\nTraining class distribution AFTER oversampling:")
print(y_train_balanced.value_counts())
 
# 7. Create a pipeline and train the model
model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight=None
    ))
])
 
model.fit(X_train_balanced, y_train_balanced)
 
# 8. Validate the model
valid_predictions = model.predict(X_valid)
print("\nValidation accuracy:",
      accuracy_score(y_valid, valid_predictions))
print("\nValidation report:")
print(classification_report(y_valid, valid_predictions))
 
# 9. Final test evaluation
test_predictions = model.predict(X_test)
print("\nTest accuracy:",
      accuracy_score(y_test, test_predictions))
print("\nTest report:")
print(classification_report(y_test, test_predictions))
 
# 10. Save the final pipeline
import joblib
joblib.dump(model, "outputs/set2_membership_pipeline.pkl")
print("\nSaved complete preprocessing + model pipeline.")


13. Run Practical 2
python Set_2/practical_2_data_splitting.py
The output displays the size of each split, the class counts before and after oversampling, validation metrics, and final test metrics. It also saves the complete fitted pipeline.
14. Understand the important output
Train / Validation / Test sizes – For 500 rows, approximately 350 rows go to training, 75 to validation, and 75 to testing. Exact class counts are determined by stratified splitting.
BEFORE oversampling – Shows the original class counts in the training set.
AFTER oversampling – Shows equal class counts after duplicating minority classes in the training set.
Validation accuracy – Measures the proportion of correct predictions on validation data.
classification_report – Shows precision, recall, F1-score, and support for each class.
set2_membership_pipeline.pkl – Stores the fitted preprocessing steps and trained classifier together.
Exam point: Never oversample before splitting. If you oversample the complete dataset, duplicated examples can appear in both training and test data, making the test result misleading.

15. What to write in the practical journal
Aim: To prepare customer data for machine learning by separating features and target, creating training, validation, and test sets, applying preprocessing through a Pipeline, preventing data leakage, and handling class imbalance.
Result: The dataset was split into training, validation, and test sets. A ColumnTransformer and Pipeline were used for preprocessing and classification. The training set was balanced using random oversampling, while validation and test sets were kept unchanged. The complete model pipeline was saved.
16. Practical 2 viva questions
Q. What is X? Ans. The independent input features.
Q. What is y? Ans. The target variable to be predicted.
Q. Why split data? Ans. To train the model and evaluate it on unseen data.
Q. What is a training set? Ans. Data used to fit the model.
Q. What is a validation set? Ans. Data used to compare or tune model choices.
Q. What is a test set? Ans. Unseen data used for final evaluation.
Q. What is data leakage? Ans. When information from outside the training data influences model training.
Q. How does Pipeline prevent leakage? Ans. It fits preprocessing steps only on the data passed to fit(), which should be the training data.
Q. What is class imbalance? Ans. When target classes have unequal numbers of examples.
Q. What is oversampling? Ans. Increasing minority-class examples by sampling or duplicating them.
Q. Why oversample only training data? Ans. To keep validation and test evaluation realistic and independent.
Q. What is stratified splitting? Ans. It keeps approximately the same class proportions in each split.

 17. Common errors and quick fixes
FileNotFoundError: customer_data.csv Run create_dataset.py first and make sure you run commands from the main PBL_Practical_Exam folder.
ModuleNotFoundError: sklearn Run: python -m pip install scikit-learn
No such file or directory: outputs Create the outputs folder before running the practicals.
OneHotEncoder error about sparse_output If using an older scikit-learn version, replace sparse_output-related settings if you added any. The code above uses the default and should work on current versions.
Feature names or transformed columns mismatch Make sure you use the same numeric_features and categorical_features lists as shown.
18. Final exam checklist
•	☐ Generate customer_data.csv before starting.
•	☐ Load the CSV and display head() and info().
•	☐ Create at least two derived features.
•	☐ Encode categorical variables.
•	☐ Scale numerical variables.
•	☐ Select relevant features and display the result.
•	☐ Separate X and y for Practical 2.
•	☐ Create train, validation, and test sets.
•	☐ Explain the leakage example and the correct Pipeline workflow.
•	☐ Show class distribution before and after training-only oversampling.
•	☐ Print evaluation results and save the fitted pipeline.
•	☐ Explain the purpose of every major step in simple words.
19. One-minute revision
Feature Engineering = Encoding + Scaling + Creating Features + Selecting Features.
Model Preparation = X/y split + Train/Validation/Test split + Pipeline + Leakage prevention + Class balancing.
Remember: fit preprocessing on training data only; oversample training data only; keep validation and test data untouched.

You’ve got this. Focus on understanding the flow and being able to explain why each step is used—not just memorizing the code.
