

SET 3
Machine Learning
& Regression
Step-by-step practical teaching guide


Goal: Build regression models, understand their coefficients, evaluate errors, compare models, detect overfitting, and use cross-validation.

This guide follows the exact two Set 3 practical questions from your PBL question paper.
Dataset used: Scikit-learn's built-in Diabetes dataset. It contains numerical input features and a continuous target, and it loads directly without manually downloading a CSV. It is suitable for demonstrating regression, although the target represents disease progression rather than house prices or sales.


 1. Understand Set 3
•	Practical Question 1 – Linear Regression Models: inspect data, prepare numerical features and continuous target, build Simple and Multiple Linear Regression, display and interpret coefficients, calculate MAE, MSE, RMSE and R², then compare test results.
•	Practical Question 2 – Regression Model Comparison: train Decision Tree Regressor, Ridge Regression and Lasso Regression; evaluate MAE, RMSE and R²; compare training and test performance; apply cross-validation; choose a suitable model.
2. Project folder setup
PBL_Practical_Exam/
│
├── outputs/
└── Set_3/
    ├── practical_1_linear_regression.py
    └── practical_2_model_comparison.py
Create the folders and two Python files. You can run the same code in Google Colab or VS Code. In Colab, create a new notebook and run each program in a code cell.
3. Install libraries
python -m pip install pandas numpy matplotlib scikit-learn
In Google Colab, scikit-learn, Pandas, NumPy and Matplotlib are normally already available. If an import fails, run this in a notebook cell:
!pip install pandas numpy matplotlib scikit-learn
4. Understand regression
Regression is a supervised machine-learning task used to predict a continuous numerical value, such as price, sales, temperature, or a score.
Important terms
•	Feature (X): an input column used by the model.
•	Target (y): the continuous value the model predicts.
•	Simple Linear Regression: predicts the target using one input feature.
•	Multiple Linear Regression: predicts the target using two or more input features.
•	Coefficient: indicates how the prediction changes when a feature increases by one unit, while other features are held constant in multiple regression.
•	Intercept: the predicted target when all input features are zero.
5. Metrics you must know
MAE – Mean Absolute Error: Average absolute difference between actual and predicted values. Lower is better.
MSE – Mean Squared Error: Average squared prediction error. Large errors receive a bigger penalty. Lower is better.
RMSE – Root Mean Squared Error: Square root of MSE. It is in the same unit as the target. Lower is better.
R² – R-squared: Measures how much target variation is explained by the model. Closer to 1 is generally better; it can be negative on test data.
Remember: For MAE, MSE and RMSE, lower is better. For R², higher is generally better.


 PRACTICAL QUESTION 1 – LINEAR REGRESSION MODELS
6. What are we going to do?
We will load the built-in Diabetes dataset. We will use the BMI feature alone for Simple Linear Regression, then use all numerical features for Multiple Linear Regression. Both models will be tested on the same test rows so the comparison is fair.
7. Complete Practical 1 code
 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
 
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
 
# 1. Load the built-in dataset
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame
 
print("First five rows:")
print(df.head())
 
print("\nDataset information:")
print(df.info())
 
print("\nSummary statistics:")
print(df.describe())
 
# 2. Separate target and features
# The target is a continuous numerical measure.
y = df["target"]
 
# Simple Linear Regression: use BMI only
X_simple = df[["bmi"]]
 
# Multiple Linear Regression: use all input columns
X_multiple = df.drop(columns=["target"])
 
# 3. Split the data
X_train_s, X_test_s, y_train, y_test = train_test_split(
    X_simple, y, test_size=0.20, random_state=42
)
 
X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
    X_multiple, y, test_size=0.20, random_state=42
)
 
# 4. Build and train Simple Linear Regression
simple_model = LinearRegression()
simple_model.fit(X_train_s, y_train)
 
# 5. Build and train Multiple Linear Regression
multiple_model = LinearRegression()
multiple_model.fit(X_train_m, y_train_m)
 
# 6. Display coefficients
print("\nSIMPLE LINEAR REGRESSION")
print("Intercept:", simple_model.intercept_)
print("BMI coefficient:", simple_model.coef_[0])
 
print("\nMULTIPLE LINEAR REGRESSION")
print("Intercept:", multiple_model.intercept_)
coefficient_table = pd.DataFrame({
    "Feature": X_multiple.columns,
    "Coefficient": multiple_model.coef_
})
print(coefficient_table)
 
# 7. Make predictions
simple_predictions = simple_model.predict(X_test_s)
multiple_predictions = multiple_model.predict(X_test_m)
 
# 8. Evaluation function
def evaluate_model(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    r2 = r2_score(actual, predicted)
 
    print("\n", name)
    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R2 Score:", r2)
 
    return [mae, mse, rmse, r2]
 
simple_scores = evaluate_model(
    "Simple Linear Regression", y_test, simple_predictions
)
 
multiple_scores = evaluate_model(
    "Multiple Linear Regression", y_test_m, multiple_predictions
)
 
# 9. Compare results
comparison = pd.DataFrame(
    [simple_scores, multiple_scores],
    columns=["MAE", "MSE", "RMSE", "R2"],
    index=["Simple Regression", "Multiple Regression"]
)
print("\nMODEL COMPARISON:")
print(comparison)
 
# 10. Plot actual vs predicted values
plt.figure(figsize=(7, 5))
plt.scatter(y_test, simple_predictions)
plt.xlabel("Actual target")
plt.ylabel("Predicted target")
plt.title("Simple Linear Regression: Actual vs Predicted")
plt.tight_layout()
plt.show()
 
plt.figure(figsize=(7, 5))
plt.scatter(y_test_m, multiple_predictions)
plt.xlabel("Actual target")
plt.ylabel("Predicted target")
plt.title("Multiple Linear Regression: Actual vs Predicted")
plt.tight_layout()
plt.show()


8. Explain the code in simple words
load_diabetes(as_frame=True) – Loads a ready-to-use regression dataset as a Pandas DataFrame.
df.head() and df.info() – Show sample rows, column names, data types and non-null counts.
y = df['target'] – Stores the continuous value that we want to predict.
X_simple = df[['bmi']] – Uses one feature only, so this is Simple Linear Regression.
X_multiple = df.drop(columns=['target']) – Uses all input features, so this is Multiple Linear Regression.
train_test_split() – Keeps some rows aside for testing the model on unseen data.
LinearRegression() – Creates the linear regression algorithm.
fit() – Trains the model using input features and known target values.
coef_ and intercept_ – Display the learned model coefficients and intercept.
predict() – Uses the trained model to predict target values.
MAE, MSE, RMSE, R² – Measure prediction error and model fit.
scatter() – Plots actual target values against predictions.
9. How to interpret coefficients
For Simple Linear Regression, the model has the form:
Predicted target = Intercept + (BMI coefficient × BMI)
If the BMI coefficient is positive, higher BMI is associated with a higher predicted target in this fitted model. The coefficient is an association learned from this dataset; do not interpret it as proof of cause and effect.
For Multiple Linear Regression, each coefficient describes the estimated change in the predicted target for a one-unit increase in that feature, keeping the other included features constant.
10. How to decide which model is better
•	Compare the two rows in the MODEL COMPARISON table.
•	The model with lower test MAE and RMSE makes smaller typical prediction errors.
•	The model with higher test R² explains more variation in the test target.
•	Do not decide using only one metric. Consider all metrics together.
11. Run Practical 1
python Set_3/practical_1_linear_regression.py
In Colab, paste the code into a cell and press the Run button. The program prints the metrics and displays two actual-versus-predicted scatter plots.
12. Journal writing – Practical 1
Aim: To build Simple Linear Regression and Multiple Linear Regression models using a dataset with numerical input features and a continuous target, and evaluate both models.
Result: Simple and Multiple Linear Regression models were trained and evaluated using MAE, MSE, RMSE and R². Their coefficients and test performance were compared to identify the better-performing model.
13. Practical 1 viva questions
Q. What is regression? Ans. A supervised learning method used to predict a continuous numerical value.
Q. What is Simple Linear Regression? Ans. Regression using one independent feature.
Q. What is Multiple Linear Regression? Ans. Regression using two or more independent features.
Q. What is a target variable? Ans. The output value that the model predicts.
Q. What is a coefficient? Ans. The estimated effect of a feature on the model prediction.
Q. What is an intercept? Ans. The predicted output when all input features are zero.
Q. What is MAE? Ans. Mean Absolute Error; the average absolute prediction error.
Q. What is MSE? Ans. Mean Squared Error; the average squared prediction error.
Q. What is RMSE? Ans. The square root of MSE, expressed in the target's unit.
Q. What is R²? Ans. A score that measures how much variation in the target is explained by the model.
Q. Which metric is better when lower? Ans. MAE, MSE and RMSE.
Q. Which metric is generally better when higher? Ans. R².

 PRACTICAL QUESTION 2 – REGRESSION MODEL COMPARISON
14. Understand the three algorithms
A. Decision Tree Regressor
A Decision Tree Regressor splits the data into smaller groups using feature-based questions. It predicts a numerical value based on the group or leaf reached.
B. Ridge Regression
Ridge Regression is linear regression with L2 regularization. It penalizes very large coefficients and can help reduce overfitting. It usually shrinks coefficients but does not force them exactly to zero.
C. Lasso Regression
Lasso Regression uses L1 regularization. It can shrink some coefficients to exactly zero, so it can also perform feature selection.
D. Overfitting and underfitting
•	Overfitting: the model performs very well on training data but much worse on test data. It has learned training-specific details.
•	Underfitting: the model performs poorly on both training and test data. It has not captured the important patterns.
E. Cross-validation
In 5-fold cross-validation, training data is divided into five parts. The model trains on four parts and validates on the remaining part. This repeats five times, and the scores are averaged. It gives a more stable comparison than one split alone.
15. Complete Practical 2 code


import pandas as pd
import numpy as np
 
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
 
# 1. Load and prepare data
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame
 
X = df.drop(columns=["target"])
y = df["target"]
 
print("Dataset shape:", df.shape)
print(df.head())
 
# 2. Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
 
# 3. Define the three models
models = {
    "Decision Tree": DecisionTreeRegressor(
        max_depth=4, random_state=42
    ),
    "Ridge": Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ]),
    "Lasso": Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("model", Lasso(alpha=0.1, max_iter=10000))
    ])
}
 
# 4. Train, predict and evaluate each model
results = []
 
for name, model in models.items():
    model.fit(X_train, y_train)
 
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)
 
    train_rmse = np.sqrt(
        mean_squared_error(y_train, train_predictions)
    )
    test_mae = mean_absolute_error(y_test, test_predictions)
    test_rmse = np.sqrt(
        mean_squared_error(y_test, test_predictions)
    )
    test_r2 = r2_score(y_test, test_predictions)
 
    # 5-fold cross-validation on training data only
    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="neg_root_mean_squared_error"
    )
    mean_cv_rmse = -cv_scores.mean()
 
    results.append({
        "Model": name,
        "Train RMSE": train_rmse,
        "Test MAE": test_mae,
        "Test RMSE": test_rmse,
        "Test R2": test_r2,
        "CV Mean RMSE": mean_cv_rmse
    })
 
# 5. Display comparison table
results_df = pd.DataFrame(results)
print("\nREGRESSION MODEL COMPARISON:")
print(results_df.round(3).to_string(index=False))
 
# 6. Select the model with lowest mean CV RMSE
best_model_name = results_df.loc[
    results_df["CV Mean RMSE"].idxmin(), "Model"
]
print("\nBest model based on cross-validation RMSE:",
      best_model_name)


16. Explain Practical 2 code
DecisionTreeRegressor(max_depth=4) – Creates a regression tree with a limited depth to control complexity.
Ridge(alpha=1.0) – Applies L2 regularization; alpha controls penalty strength.
Lasso(alpha=0.1) – Applies L1 regularization; alpha controls penalty strength.
StandardScaler() – Scales features before Ridge and Lasso so regularization treats feature magnitudes fairly.
Pipeline() – Keeps scaling and the regression estimator together. During cross-validation, scaling is fitted separately within each training fold.
Train RMSE – Measures model error on the same training data used to fit it.
Test MAE / RMSE / R² – Measures performance on held-out test data.
cross_val_score() – Runs five-fold cross-validation using only the training set.
neg_root_mean_squared_error – Scikit-learn returns negative error scores because its scoring convention treats larger scores as better; the code changes the sign to show positive RMSE.
idxmin() – Finds the row with the smallest average cross-validation RMSE.
17. Detect overfitting and underfitting
•	If Train RMSE is very low but Test RMSE is much higher, the model may be overfitting.
•	If both Train RMSE and Test RMSE are high, the model may be underfitting.
•	If the two errors are reasonably close and both are relatively low, the model may generalize better.
Do not use a fixed universal RMSE threshold. Compare the train/test gap and the scores across models on the same dataset.
18. Select the best model
The example selects the model with the lowest mean cross-validation RMSE on the training data. Then inspect its held-out test RMSE, MAE and R². The final choice should consider both validation evidence and the problem context; do not choose a model only because its training score is best.
19. Run Practical 2
python Set_3/practical_2_model_comparison.py
The output is a comparison table containing training RMSE, test MAE, test RMSE, test R² and average cross-validation RMSE.
20. Journal writing – Practical 2
Aim: To train and compare Decision Tree Regressor, Ridge Regression and Lasso Regression models using evaluation metrics and cross-validation.
Result: Three regression models were trained and evaluated. Training and test RMSE were compared to identify possible overfitting or underfitting. Five-fold cross-validation was used to compare model performance, and the most suitable model was selected based on the results.
21. Practical 2 viva questions
Q. What is a Decision Tree Regressor? Ans. A tree-based model that predicts a continuous numerical value.
Q. What is Ridge Regression? Ans. Linear regression with L2 regularization.
Q. What is Lasso Regression? Ans. Linear regression with L1 regularization.
Q. What is regularization? Ans. A penalty added to discourage overly complex model coefficients.
Q. What is overfitting? Ans. When a model performs well on training data but poorly on unseen data.
Q. What is underfitting? Ans. When a model performs poorly on both training and test data.
Q. What is cross-validation? Ans. A method that repeats training and validation across different folds of the training data.
Q. What is 5-fold cross-validation? Ans. The training data is split into five parts and each part is used once for validation.
Q. Why scale features for Ridge and Lasso? Ans. Because regularization penalizes coefficients and feature scales can affect the penalty.
Q. Can Lasso set coefficients to zero? Ans. Yes. Lasso can set some coefficients exactly to zero.
Q. How do you identify overfitting? Ans. A much lower training error than test error can indicate overfitting.
Q. How do you choose a model? Ans. Compare cross-validation and test metrics, complexity and the problem requirements.

 22. Common errors and quick fixes
ModuleNotFoundError: sklearn – Install with python -m pip install scikit-learn, or !pip install scikit-learn in Colab.
NameError: np is not defined – Make sure import numpy as np is at the top.
NameError: pd is not defined – Make sure import pandas as pd is at the top.
Code cell runs out of order in Colab – Use Runtime → Run all, or run the import and dataset cells before later cells.
Results differ slightly – Check that random_state=42 is included in train_test_split and model settings.
Plot does not appear – In Colab, run the cell again. In a local script, make sure plt.show() is included.
23. Final exam checklist
•	☐ Load and inspect a regression dataset.
•	☐ Identify numerical input features and a continuous target.
•	☐ Build Simple Linear Regression using one feature.
•	☐ Build Multiple Linear Regression using multiple features.
•	☐ Display and explain coefficients and intercept.
•	☐ Calculate MAE, MSE, RMSE and R² for both models.
•	☐ Compare the two models using test performance.
•	☐ Train Decision Tree, Ridge and Lasso regression models.
•	☐ Compare training and test RMSE to discuss overfitting or underfitting.
•	☐ Use five-fold cross-validation on training data.
•	☐ Select a model and justify the choice with metrics.
24. One-minute revision
Simple Linear Regression = one input feature. Multiple Linear Regression = multiple input features.
MAE / MSE / RMSE: lower is better. R²: higher is generally better.
Decision Tree = splits data into groups. Ridge = L2 penalty. Lasso = L1 penalty and can set coefficients to zero.
Overfitting = training error low, test error much higher. Underfitting = both errors high.
Cross-validation = repeat validation across folds of the training data.

You’ve got this! Understand the model flow, know what each metric means, and practise explaining why the models are being compared.
