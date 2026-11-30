

SET 4
Supervised Learning
& Classification
Step-by-step practical teaching guide


Goal: Prepare classification data, train Logistic Regression, Decision Tree, Random Forest and KNN models, evaluate their predictions, and understand precision, recall, F1-score and ROC-AUC.

This guide follows the two Set 4 practical questions from your uploaded PBL question paper.
Dataset used: Scikit-learn's Breast Cancer Wisconsin dataset for Practical 2 (built in, binary target). For Practical 1, this guide creates a small synthetic student dataset with study hours, attendance and internal marks, because the practical question specifically names those student features.


 1. Understand Set 4
•	Practical Question 1 – Classification Model Development: predict whether a student will pass or fail using study hours, attendance and internal assessment marks. Split into training and test sets with stratification where appropriate. Train Logistic Regression and Decision Tree. Generate predictions, confusion matrices, accuracy, precision, recall and F1-score, then compare.
•	Practical Question 2 – Classification Model Evaluation and Tuning: train Random Forest and KNN on a suitable binary or multiclass dataset. Evaluate with classification report and confusion matrix. For binary classification, plot ROC curve and calculate ROC-AUC. Experiment with threshold or hyperparameters and observe precision/recall effects. Explain class imbalance and recommend a suitable model.
2. Folder setup
PBL_Practical_Exam/
│
├── outputs/
└── Set_4/
    ├── create_student_data.py
    ├── practical_1_student_classification.py
    └── practical_2_rf_knn.py
The code works in Google Colab and VS Code. In Colab, paste each program into a separate code cell. In VS Code, save the programs as the filenames above.
3. Install libraries
python -m pip install pandas numpy matplotlib scikit-learn
In Google Colab, these libraries are usually preinstalled. If needed, run:
!pip install pandas numpy matplotlib scikit-learn
4. Classification basics
Classification is a supervised machine-learning task that predicts a category or class, such as Pass/Fail, Spam/Not Spam, or Disease/No Disease.
•	Binary classification: exactly two classes, for example Pass and Fail.
•	Multiclass classification: more than two classes, for example Bronze, Silver and Gold.
•	Features (X): input columns used to predict the class.
•	Target (y): the class that the model must predict.
5. Evaluation metrics in simple words
Confusion Matrix: A table that compares actual classes with predicted classes. In binary classification it contains True Positive, True Negative, False Positive and False Negative counts.
Accuracy: Correct predictions divided by all predictions.
Precision: Out of all predicted positive cases, how many were actually positive.
Recall: Out of all actual positive cases, how many did the model correctly identify.
F1-score: Harmonic mean of precision and recall. Useful when both matter.
ROC Curve: Shows the trade-off between true positive rate and false positive rate at different thresholds.
ROC-AUC: Area under the ROC curve. A value closer to 1 indicates stronger class separation; around 0.5 is similar to random ranking.
Remember: Accuracy alone can be misleading when one class is much more common than another. Check precision, recall, F1-score and the confusion matrix too.


 PRACTICAL QUESTION 1 – CLASSIFICATION MODEL DEVELOPMENT
6. Create student dataset
The question specifies study hours, attendance and internal assessment marks. This program generates practice data with those columns and a Pass/Fail target. The data is synthetic for learning and demonstrating the workflow.

 import numpy as np
import pandas as pd
from pathlib import Path
 
np.random.seed(42)
n = 400
 
study_hours = np.round(np.random.uniform(0, 8, n), 1)
attendance = np.random.randint(40, 101, n)
internal_marks = np.random.randint(5, 51, n)
 
# Create a simple score-based rule to generate sample labels.
score = (
    study_hours * 4
    + attendance * 0.20
    + internal_marks * 0.70
    + np.random.normal(0, 5, n)
)
 
result = np.where(score >= 55, "Pass", "Fail")
 
df = pd.DataFrame({
    "Study_Hours": study_hours,
    "Attendance": attendance,
    "Internal_Marks": internal_marks,
    "Result": result
})
 
Path("outputs").mkdir(exist_ok=True)
df.to_csv("outputs/student_pass_fail.csv", index=False)
 
print("Student dataset created!")
print(df.head())
print("\nClass distribution:")
print(df["Result"].value_counts())
Run the data creation program
python Set_4/create_student_data.py
In Colab, run the code cell above. It creates outputs/student_pass_fail.csv in the current notebook environment. If you use Colab, you can also keep using the df DataFrame directly in later cells.
7. Understand the models
A. Logistic Regression
Despite its name, Logistic Regression is used for classification. It estimates the probability of a class. For binary classification, the sigmoid function maps a value to a probability between 0 and 1. The default decision threshold is usually 0.5.
B. Decision Tree Classifier
A Decision Tree makes decisions using feature-based questions, such as whether attendance is greater than a chosen value. It follows branches until it reaches a predicted class.
8. Practical 1 – complete code


import pandas as pd
import matplotlib.pyplot as plt
 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
 
# 1. Load student dataset
df = pd.read_csv("outputs/student_pass_fail.csv")
 
print("First five rows:")
print(df.head())
print("\nDataset information:")
print(df.info())
print("\nClass distribution:")
print(df["Result"].value_counts())
 
# 2. Separate features and target
X = df[["Study_Hours", "Attendance", "Internal_Marks"]]
y = df["Result"]
 
# 3. Split data using stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20,
    random_state=42, stratify=y
)
 
print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))
 
# 4. Create two classification models
logistic_model = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])
 
tree_model = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)
 
models = {
    "Logistic Regression": logistic_model,
    "Decision Tree": tree_model
}
 
# 5. Train, predict and evaluate
results = []
 
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
 
    cm = confusion_matrix(
        y_test, predictions, labels=["Fail", "Pass"]
    )
 
    print("\n", name)
    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
 
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, pos_label="Pass", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, pos_label="Pass", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, pos_label="Pass", zero_division=0
    )
 
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })
 
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Fail", "Pass"]
    )
    display.plot()
    plt.title(name)
    plt.tight_layout()
    plt.show()
 
# 6. Compare models
comparison = pd.DataFrame(results)
print("\nMODEL COMPARISON:")
print(comparison.round(3).to_string(index=False))


9. Explain Practical 1 code
X and y – X contains Study_Hours, Attendance and Internal_Marks. y contains Pass/Fail.
stratify=y – Keeps approximately the same Pass/Fail class proportion in training and test data.
StandardScaler – Scales numerical features. It is inside the Pipeline so it is fitted using training data only.
LogisticRegression – Builds a classification model that estimates class probabilities.
DecisionTreeClassifier – Builds a tree of feature-based decisions to predict a class.
fit() – Trains the model using the training data.
predict() – Predicts Pass or Fail for test records.
confusion_matrix() – Counts correct and incorrect predictions by actual and predicted class.
accuracy_score() – Calculates the overall proportion of correct predictions.
precision_score() – Measures how reliable positive predictions are. Here, Pass is treated as the positive class.
recall_score() – Measures how many actual Pass cases were identified.
f1_score() – Combines precision and recall into one score.
10. Understand the confusion matrix
This program sets the class order to Fail first and Pass second. The confusion matrix therefore has:
•	Top-left: actual Fail predicted as Fail.
•	Top-right: actual Fail predicted as Pass.
•	Bottom-left: actual Pass predicted as Fail.
•	Bottom-right: actual Pass predicted as Pass.
A false positive here means the model predicted Pass when the actual result was Fail. A false negative means the model predicted Fail when the actual result was Pass.
11. Compare the models
Look at the MODEL COMPARISON table. Higher accuracy, precision, recall and F1-score are generally desirable, but the most important metric depends on the application. For a student-support system, missing a student who is actually at risk may be costly, so recall for the at-risk/Fail class may matter more. If that is the goal, explicitly set Fail as the positive class when calculating precision and recall.
12. Journal writing – Practical 1
Aim: To develop Logistic Regression and Decision Tree classification models to predict student Pass/Fail status using study hours, attendance and internal assessment marks.
Result: The student dataset was prepared and split into training and test sets using stratification. Logistic Regression and Decision Tree models were trained. Predictions were evaluated using confusion matrices, accuracy, precision, recall and F1-score, and the models were compared.
13. Practical 1 viva questions
Q. What is classification? Ans. A supervised learning task that predicts a category or class.
Q. What is binary classification? Ans. Classification with two possible classes, such as Pass and Fail.
Q. Why use Logistic Regression for classification? Ans. It estimates class probabilities and predicts a class using a decision threshold.
Q. What is the sigmoid function? Ans. A function that maps a value to a probability between 0 and 1.
Q. What is a Decision Tree? Ans. A model that predicts by following feature-based decision rules.
Q. What is stratification? Ans. Keeping class proportions approximately the same in each data split.
Q. What is a confusion matrix? Ans. A table comparing actual classes with predicted classes.
Q. What is precision? Ans. The proportion of predicted positives that are truly positive.
Q. What is recall? Ans. The proportion of actual positives correctly identified.
Q. What is F1-score? Ans. The harmonic mean of precision and recall.
Q. Why scale for Logistic Regression? Ans. Scaling can help optimization and makes feature magnitudes comparable.
Q. Why is scaling not always required for a Decision Tree? Ans. Tree splits depend on feature ordering, so scaling usually does not change the split order.

 PRACTICAL QUESTION 2 – CLASSIFICATION MODEL EVALUATION AND TUNING
14. Dataset for Practical 2
We use the built-in Breast Cancer Wisconsin dataset from Scikit-learn. It is a binary classification dataset with numerical measurements and two classes: malignant and benign. It loads directly, so you do not need to download a file.
15. Understand Random Forest and KNN
A. Random Forest Classifier
Random Forest trains many Decision Trees using different samples and feature subsets. The trees vote, and the most common class becomes the prediction. Combining trees can improve stability compared with one tree.
B. K-Nearest Neighbors (KNN)
KNN predicts a new record by finding its K nearest training records and taking a majority vote among their classes. Because it uses distances, feature scaling is important.
C. Decision threshold
A classifier may produce a probability. The decision threshold converts that probability into a class. Lowering the threshold for the positive class usually increases recall but may reduce precision. Raising it usually increases precision but may reduce recall.
16. Practical 2 – complete code


import pandas as pd
import matplotlib.pyplot as plt
 
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
    precision_score,
    recall_score
)
 
# 1. Load dataset
data = load_breast_cancer(as_frame=True)
X = data.data
y = data.target
 
print("Dataset shape:", X.shape)
print("\nClass names:", data.target_names)
print("\nClass distribution:")
print(y.value_counts())
 
# 2. Split with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20,
    random_state=42, stratify=y
)
 
# 3. Create models
random_forest = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)
 
knn = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("classifier", KNeighborsClassifier(n_neighbors=5))
])
 
models = {
    "Random Forest": random_forest,
    "KNN": knn
}
 
# 4. Train and evaluate each model
for name, model in models.items():
    model.fit(X_train, y_train)
 
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
 
    print("\n", name)
    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, target_names=data.target_names
    ))
 
    cm = confusion_matrix(y_test, predictions)
    print("Confusion Matrix:")
    print(cm)
 
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=data.target_names
    )
    display.plot()
    plt.title(name)
    plt.tight_layout()
    plt.show()
 
    # ROC curve and ROC-AUC for binary classification
    fpr, tpr, thresholds = roc_curve(y_test, probabilities)
    auc_value = roc_auc_score(y_test, probabilities)
 
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"{name} AUC = {auc_value:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {name}")
    plt.legend()
    plt.tight_layout()
    plt.show()
 
    print("ROC-AUC:", auc_value)
 
# 5. Demonstrate threshold effect using Random Forest
rf_probabilities = random_forest.predict_proba(X_test)[:, 1]
 
for threshold in [0.30, 0.50, 0.70]:
    threshold_predictions = (
        rf_probabilities >= threshold
    ).astype(int)
 
    precision = precision_score(
        y_test, threshold_predictions, zero_division=0
    )
    recall = recall_score(
        y_test, threshold_predictions, zero_division=0
    )
 
    print("\nThreshold:", threshold)
    print("Precision:", precision)
    print("Recall:", recall)

   
17. Important note about target classes
In this built-in dataset, target value 0 means malignant and target value 1 means benign. The code uses class 1 as the positive class for ROC and threshold demonstration. In a medical screening scenario, you may instead want malignant (class 0) to be the positive class, because missing a malignant case is especially serious. If you change the positive class, reverse the probability column and adjust labels consistently.
Threshold tip: The threshold loop uses probability for class 1 (benign). A lower threshold predicts more records as benign; a higher threshold predicts fewer records as benign. The precision/recall trade-off depends on the dataset and model.

18. Explain the Practical 2 code
load_breast_cancer() – Loads the ready-made binary classification dataset.
RandomForestClassifier() – Builds an ensemble of decision trees.
n_estimators=200 – Uses 200 trees in the forest.
class_weight='balanced' – Adjusts class weights inversely to class frequency during training.
KNeighborsClassifier(n_neighbors=5) – Predicts using the five nearest training records.
StandardScaler() – Scales numerical measurements before KNN distance calculations.
predict_proba() – Returns estimated probabilities for each class.
classification_report() – Displays precision, recall, F1-score and support for each class.
roc_curve() – Calculates false-positive and true-positive rates across thresholds.
roc_auc_score() – Calculates the area under the ROC curve.
threshold – Changes how a probability is converted into a predicted class.
19. How class imbalance affects evaluation
If one class is much more common, a model may achieve high accuracy by mostly predicting the majority class while missing minority cases. Use a confusion matrix, per-class precision/recall/F1, stratified splitting, and class_weight or resampling when appropriate. The Random Forest example uses class_weight='balanced'. Do not balance the test set; evaluate on the original held-out distribution.
20. How to recommend a model
•	Compare Random Forest and KNN using per-class precision, recall, F1-score, confusion matrices and ROC-AUC.
•	If missing positive cases is costly, prioritize recall for that positive class.
•	If false alarms are costly, precision may matter more.
•	KNN needs scaling; Random Forest generally does not require feature scaling.
•	Choose based on the application, not accuracy alone.
21. Journal writing – Practical 2
Aim: To train and evaluate Random Forest and K-Nearest Neighbors classifiers using a binary classification dataset, classification report, confusion matrix, ROC curve and ROC-AUC, and observe the effect of decision threshold on precision and recall.
Result: Random Forest and KNN models were trained and evaluated. Classification reports and confusion matrices were generated. ROC curves and ROC-AUC were calculated for the binary target. Different decision thresholds were tested to observe their effect on precision and recall. Class imbalance and model suitability were discussed.
22. Practical 2 viva questions
Q. What is Random Forest? Ans. An ensemble model that combines predictions from multiple decision trees.
Q. What is KNN? Ans. A model that predicts a class based on the nearest training examples.
Q. Why scale features for KNN? Ans. Because KNN uses distances and large-scale features can dominate those distances.
Q. What is n_neighbors? Ans. The number of nearby training points used to make a KNN prediction.
Q. What is ROC curve? Ans. A plot of true positive rate against false positive rate at different thresholds.
Q. What is ROC-AUC? Ans. The area under the ROC curve; it measures ranking/separation ability.
Q. What is a decision threshold? Ans. The probability cutoff used to decide the predicted class.
Q. What happens when the positive-class threshold is lowered? Ans. Recall often increases, while precision may decrease.
Q. What is class imbalance? Ans. When some target classes have many more examples than others.
Q. What does class_weight='balanced' do? Ans. It gives more weight to less frequent classes during model training.
Q. Why not balance the test set? Ans. The test set should represent the original unseen data distribution.
Q. Which model needs scaling here? Ans. KNN needs scaling; Random Forest generally does not.

 23. Common errors and quick fixes
FileNotFoundError for student_pass_fail.csv – Run create_student_data.py first. In Colab, make sure the CSV was created in the current session.
ModuleNotFoundError: sklearn – Run python -m pip install scikit-learn, or !pip install scikit-learn in Colab.
ValueError: target has only one class – Check the generated target distribution and make sure both Pass and Fail appear.
UndefinedMetricWarning – A model may not have predicted any examples of one class. Use zero_division=0 and inspect the confusion matrix.
Different results each time – Keep random_state=42 in data splitting and model definitions.
Colab cannot find local file – Re-run the cell that creates the CSV, or upload/mount the file into the current Colab session.
24. Final exam checklist
•	☐ Prepare student data with study hours, attendance and internal marks.
•	☐ Identify Pass/Fail as the target.
•	☐ Split into training and test sets using stratify=y.
•	☐ Train Logistic Regression and Decision Tree.
•	☐ Generate predictions and confusion matrices.
•	☐ Calculate accuracy, precision, recall and F1-score.
•	☐ Compare both models.
•	☐ Train Random Forest and KNN on a binary dataset.
•	☐ Print classification reports and confusion matrices.
•	☐ Plot ROC curves and calculate ROC-AUC.
•	☐ Change the decision threshold and compare precision and recall.
•	☐ Explain class imbalance and model choice.
25. One-minute revision
Classification predicts categories. Logistic Regression predicts class probabilities; Decision Tree uses decision rules.
Random Forest combines many trees. KNN predicts from nearby examples and needs feature scaling.
Confusion Matrix = actual vs predicted. Accuracy = overall correctness. Precision = quality of positive predictions. Recall = positive cases found. F1 = balance of precision and recall.
ROC curve compares true-positive rate with false-positive rate. ROC-AUC summarizes the curve. Threshold changes can trade precision against recall.
Class imbalance can make accuracy misleading. Inspect per-class metrics and keep the test data in its original distribution.

You’re getting close! Practise explaining the meaning of each metric and why the model is suitable for the task—not just running the code.
