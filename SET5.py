

SET 5
Unsupervised Learning
& Model Deployment
Step-by-step practical teaching guide


Goal: Create customer segments with K-Means and PCA, then build a small machine-learning workflow that saves a model, accepts inputs, returns predictions, and includes a monitoring plan.

This guide follows the two Set 5 practical questions in your uploaded PBL question paper.
Datasets used: Practical 1 uses a synthetic customer dataset with Annual_Income and Spending_Score. Practical 2 uses Scikit-learn's built-in Breast Cancer dataset for a binary classification workflow. Both are suitable practice examples; the customer records are synthetic.


 1. Understand Set 5
•	Practical Question 1 – Clustering and Dimensionality Reduction: inspect and prepare customer data using annual income and spending score, scale numerical features, apply K-Means, use elbow method or silhouette score to select clusters, visualize and describe segments, apply PCA and visualize transformed data, interpret clusters and suggest a business action for each segment.
•	Practical Question 2 – Model Saving, API, and Monitoring Plan: train and evaluate a classification or regression model, save the model and required preprocessing pipeline, create a prediction interface or REST API, test at least three sample inputs, and prepare a monitoring plan for prediction quality, data changes and model performance.
2. Folder setup
PBL_Practical_Exam/
│
├── outputs/
└── Set_5/
    ├── create_customer_data.py
    ├── practical_1_kmeans_pca.py
    └── practical_2_save_predict.py
The programs work in Google Colab and VS Code. In Colab, run each program in a separate code cell. In VS Code, save each program with the filename shown.
3. Install libraries
python -m pip install pandas numpy matplotlib scikit-learn joblib
In Google Colab, these packages are usually available already. If needed, run:
!pip install pandas numpy matplotlib scikit-learn joblib
4. Understand the important concepts
Unsupervised Learning: A machine-learning approach that finds patterns or groups in data without a labelled target column.
Clustering: Grouping similar records together. K-Means is a common clustering algorithm.
K-Means: Partitions data into K clusters by assigning each point to its nearest cluster centre and updating centres repeatedly.
Elbow Method: Runs K-Means for different K values and plots the within-cluster sum of squares (inertia). Look for a bend or elbow where improvement begins to slow.
Silhouette Score: Measures how well each point fits its own cluster compared with other clusters. It ranges from -1 to 1; higher is generally better.
PCA: Principal Component Analysis reduces the number of numerical dimensions while retaining as much variation as possible.
Model Deployment: Making a trained model available so that new input data can receive predictions.
Monitoring: Checking the model after deployment to make sure input data and prediction quality remain acceptable.

 PRACTICAL QUESTION 1 – CLUSTERING AND DIMENSIONALITY REDUCTION
5. Create the customer dataset
The question asks to segment customers using annual income and spending score. This program creates 300 sample customers with those two fields.

import numpy as np
import pandas as pd
from pathlib import Path
 
np.random.seed(42)
 
# Create three broad sample customer groups
group_1 = np.column_stack([
    np.random.normal(30, 7, 100),   # Annual income (thousand units)
    np.random.normal(25, 8, 100)    # Spending score
])
 
group_2 = np.column_stack([
    np.random.normal(70, 10, 100),
    np.random.normal(75, 10, 100)
])
 
group_3 = np.column_stack([
    np.random.normal(75, 9, 100),
    np.random.normal(25, 8, 100)
])
 
customers = np.vstack([group_1, group_2, group_3])
customers = np.clip(customers, 1, 100)
 
df = pd.DataFrame(
    customers,
    columns=["Annual_Income", "Spending_Score"]
)
 
Path("outputs").mkdir(exist_ok=True)
df.to_csv("outputs/customer_segments.csv", index=False)
 
print("Customer dataset created!")
print(df.head())
print("\nDataset information:")
print(df.info())
print("\nSummary statistics:")
print(df.describe())
Run it
python Set_5/create_customer_data.py
This creates outputs/customer_segments.csv. In Colab, the file is created in the notebook session. The values are synthetic practice data, not real customer records.
6. Why do we scale numerical features?
K-Means uses distances to decide which points are close to each other. If one feature has a much larger numerical range, it can dominate the distance calculation. StandardScaler puts both numerical features on a comparable scale.
7. Practical 1 – complete code


import pandas as pd
import matplotlib.pyplot as plt
 
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
 
# 1. Load customer data
df = pd.read_csv("outputs/customer_segments.csv")
 
print("First five rows:")
print(df.head())
print("\nSummary:")
print(df.describe())
 
# 2. Select the two customer features
X = df[["Annual_Income", "Spending_Score"]]
 
# 3. Scale the numerical features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
 
# 4. Elbow method and silhouette score
inertias = []
silhouette_scores = []
k_values = range(2, 8)
 
for k in k_values:
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    labels = kmeans.fit_predict(X_scaled)
 
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(
        silhouette_score(X_scaled, labels)
    )
 
# Plot elbow curve
plt.figure(figsize=(7, 5))
plt.plot(list(k_values), inertias, marker="o")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.tight_layout()
plt.show()
 
# Plot silhouette scores
plt.figure(figsize=(7, 5))
plt.plot(list(k_values), silhouette_scores, marker="o")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score for Different K")
plt.tight_layout()
plt.show()
 
# 5. Choose K after inspecting the plots.
# For this generated dataset, start with K=3.
best_k = 3
 
kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)
 
df["Cluster"] = kmeans.fit_predict(X_scaled)
 
# 6. Visualize clusters using original feature values
plt.figure(figsize=(8, 6))
for cluster_id in sorted(df["Cluster"].unique()):
    part = df[df["Cluster"] == cluster_id]
    plt.scatter(
        part["Annual_Income"],
        part["Spending_Score"],
        label=f"Cluster {cluster_id}"
    )
 
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segments using K-Means")
plt.legend()
plt.tight_layout()
plt.show()
 
# 7. Describe each segment using averages
print("\nCluster summary:")
cluster_summary = df.groupby("Cluster")[
    ["Annual_Income", "Spending_Score"]
].mean()
print(cluster_summary.round(2))
 
# 8. Apply PCA to reduce dimensions to two components
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
 
pca_df = pd.DataFrame(
    X_pca,
    columns=["PC1", "PC2"]
)
pca_df["Cluster"] = df["Cluster"].values
 
plt.figure(figsize=(8, 6))
for cluster_id in sorted(pca_df["Cluster"].unique()):
    part = pca_df[pca_df["Cluster"] == cluster_id]
    plt.scatter(
        part["PC1"],
        part["PC2"],
        label=f"Cluster {cluster_id}"
    )
 
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Customer Clusters after PCA")
plt.legend()
plt.tight_layout()
plt.show()
 
print("\nPCA explained variance ratio:")
print(pca.explained_variance_ratio_)
print(
    "Total variance retained:",
    pca.explained_variance_ratio_.sum()
)
 
# 9. Save customer cluster labels
df.to_csv("outputs/customer_clusters.csv", index=False)
print("\nSaved outputs/customer_clusters.csv")


8. Explain the Practical 1 code
StandardScaler() – Creates a scaler that standardizes the two customer features.
fit_transform() – Learns the feature scaling values and transforms the data.
KMeans(n_clusters=k) – Creates a K-Means model with a selected number of clusters.
inertia_ – Measures the sum of squared distances from points to their assigned cluster centres.
silhouette_score() – Measures how well-separated the clusters are.
Elbow plot – Helps find a K value where adding more clusters gives smaller improvements.
df['Cluster'] – Stores the cluster label assigned to each customer.
groupby('Cluster').mean() – Calculates average income and spending score for each customer segment.
PCA(n_components=2) – Reduces the scaled data to two principal components for visualization.
explained_variance_ratio_ – Shows how much data variation each principal component explains.
to_csv() – Saves the customer data with its cluster labels.
9. How to interpret customer segments
Use the printed cluster summary to identify each segment. Cluster numbers are arbitrary: Cluster 0 is not automatically better than Cluster 1. Describe groups using their average income and spending score.
•	High income + high spending score: valuable/high-spending customers. Business action: reward loyalty and offer premium benefits.
•	High income + low spending score: customers with spending potential. Business action: personalized offers or product recommendations.
•	Low income + low spending score: lower-spending customers. Business action: affordable bundles or budget-friendly promotions.
Your actual cluster IDs may differ. Match the business description to the averages printed by your own program, rather than assuming a particular cluster number.
10. What is PCA doing here?
PCA creates new axes called principal components. PC1 captures the largest possible variation, and PC2 captures the next largest variation while being perpendicular to PC1. In this practical there are already two original features, so PCA produces a two-dimensional representation for visualization and demonstrates the technique. In a dataset with many features, PCA can reduce many dimensions to two or three.
11. Journal writing – Practical 1
Aim: To segment customers using annual income and spending score with K-Means clustering, select a suitable number of clusters using the elbow method or silhouette score, visualize customer segments, and apply PCA for dimensionality reduction.
Result: Customer data was inspected and scaled. K-Means clustering was applied and the number of clusters was examined using the elbow and silhouette methods. Clusters were visualized and summarized. PCA was applied to transform the data into principal components, and business actions were suggested for the identified customer segments.
12. Practical 1 viva questions
Q. What is unsupervised learning? Ans. Learning patterns from data without a labelled target.
Q. What is clustering? Ans. Grouping similar data points together.
Q. What is K-Means? Ans. A clustering algorithm that divides data into K groups using cluster centres.
Q. What does K mean? Ans. The number of clusters.
Q. Why scale data before K-Means? Ans. K-Means uses distances, so features should have comparable scales.
Q. What is the elbow method? Ans. A method that plots inertia for different K values and looks for a bend.
Q. What is inertia? Ans. The sum of squared distances between points and their assigned cluster centres.
Q. What is silhouette score? Ans. A measure of how well a point fits its cluster compared with other clusters.
Q. What is PCA? Ans. A dimensionality-reduction technique that creates principal components.
Q. What is a principal component? Ans. A new feature formed as a linear combination of the original features.
Q. Are cluster labels meaningful by themselves? Ans. No. Interpret clusters using their feature values and summaries.
Q. What is explained variance ratio? Ans. The proportion of data variation explained by each principal component.

 PRACTICAL QUESTION 2 – MODEL SAVING, API, AND MONITORING PLAN
13. Understand the workflow
We will train a Logistic Regression classifier using the built-in Breast Cancer dataset. We will place scaling and the classifier inside one Pipeline, evaluate it, save the complete pipeline using joblib, reload it, and make predictions for three sample inputs.
•	Train model: learn patterns from training data.
•	Evaluate: measure performance on unseen test data.
•	Save: store the fitted pipeline in a file.
•	Load: read the saved pipeline back into Python.
•	Predict: send new input values to the loaded pipeline and receive a class prediction.
 
14. Practical 2 – complete code


import pandas as pd
import joblib
from pathlib import Path
 
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
 
# 1. Load dataset
data = load_breast_cancer(as_frame=True)
X = data.data
y = data.target
 
print("Features:", list(X.columns))
print("Target classes:", list(data.target_names))
 
# 2. Split into training and test data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20,
    random_state=42, stratify=y
)
 
# 3. Create a complete preprocessing + model pipeline
model_pipeline = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=5000))
])
 
# 4. Train the pipeline
model_pipeline.fit(X_train, y_train)
 
# 5. Evaluate on test data
predictions = model_pipeline.predict(X_test)
 
print("\nTest accuracy:")
print(accuracy_score(y_test, predictions))
 
print("\nClassification report:")
print(classification_report(
    y_test, predictions, target_names=data.target_names
))
 
# 6. Save the full pipeline
Path("outputs").mkdir(exist_ok=True)
joblib.dump(
    model_pipeline,
    "outputs/cancer_prediction_pipeline.pkl"
)
print("\nModel pipeline saved!")
 
# 7. Load the saved pipeline
loaded_model = joblib.load(
    "outputs/cancer_prediction_pipeline.pkl"
)
print("Saved pipeline loaded!")
 
# 8. Create a simple prediction interface
def predict_new_record(input_values):
    # Input must use the same feature names as training data.
    input_df = pd.DataFrame(
        [input_values],
        columns=X.columns
    )
 
    predicted_class = loaded_model.predict(input_df)[0]
    predicted_probabilities = loaded_model.predict_proba(input_df)[0]
 
    class_name = data.target_names[predicted_class]
    confidence = predicted_probabilities[predicted_class]
 
    return {
        "prediction": class_name,
        "confidence": round(float(confidence), 3)
    }
 
# 9. Test with three real rows held out from training
for sample_number in range(3):
    sample = X_test.iloc[sample_number].to_dict()
    result = predict_new_record(sample)
 
    print(f"\nSample {sample_number + 1}")
    print("Prediction:", result["prediction"])
    print("Confidence:", result["confidence"])


15. Explain Practical 2 code
Pipeline() – Combines preprocessing and the model so the same steps are applied during training and prediction.
StandardScaler() – Learns scaling parameters from training data and scales later inputs consistently.
LogisticRegression() – Trains a binary classification model.
train_test_split() – Keeps a portion of data unseen for final evaluation.
accuracy_score() – Calculates the proportion of correct test predictions.
joblib.dump() – Saves the fitted pipeline to a file.
joblib.load() – Loads the saved pipeline back into Python.
predict() – Returns the predicted class for new input data.
predict_proba() – Returns the estimated probability for each class.
predict_new_record() – A simple prediction interface that accepts one record and returns its predicted class and confidence.
16. Why save the whole pipeline?
The model was trained using standardized features. If you save only the Logistic Regression estimator and forget the scaler, new data may be processed incorrectly. Saving the complete Pipeline preserves both the preprocessing step and the trained classifier.
17. Three sample input tests
The program tests three held-out records from X_test. This is useful because their feature columns and data types already match the training dataset. The interface returns the predicted class and the model's probability for that predicted class.
Important: The dataset is for educational classification practice, not for making real medical diagnoses. Model confidence is not a medical certainty.

18. Optional: turn the prediction function into a REST API
The question allows either a simple prediction interface or a REST API. The function above satisfies the simple-interface option. If you want to demonstrate an API, install FastAPI and Uvicorn:
python -m pip install fastapi uvicorn
Create api.py in the Set_5 folder. This example expects the saved model file to be in the outputs folder and uses the dataset feature names.

 
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
 
app = FastAPI(title="Classification Prediction API")
 
model = joblib.load(
    "outputs/cancer_prediction_pipeline.pkl"
)
 
# Load feature names from the built-in dataset.
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
feature_names = list(data.feature_names)
class_names = list(data.target_names)
 
class PredictionInput(BaseModel):
    values: dict[str, float]
 
@app.post("/predict")
def predict(payload: PredictionInput):
    row = pd.DataFrame(
        [payload.values],
        columns=feature_names
    )
    prediction = int(model.predict(row)[0])
    probabilities = model.predict_proba(row)[0]
 
    return {
        "prediction": class_names[prediction],
        "confidence": float(probabilities[prediction])
    }
Run the API from the main project folder:
uvicorn Set_5.api:app --reload
Open http://127.0.0.1:8000/docs in a browser to test the endpoint. For the exam, use the simple function if you do not have time to set up an API.
19. Monitoring plan after deployment
A monitoring plan explains how we will check whether the deployed model continues to work well.
Prediction quality: When true labels become available, compare predictions with actual results. Track accuracy, precision, recall, F1-score and confusion matrix over time.
Data changes (data drift): Monitor input feature distributions, missing values, unusual ranges and category changes. Compare new input data with the training data.
Model performance: Track evaluation metrics on recent labelled data. Investigate if performance decreases below an agreed threshold.
Prediction volume and errors: Track number of predictions, response time, failed requests and invalid inputs.
Retraining plan: If input patterns or model performance change significantly, collect recent labelled data, retrain, validate and test the new model before replacing the old one.
20. Journal writing – Practical 2
Aim: To build an end-to-end classification workflow by training and evaluating a model, saving the trained model and preprocessing pipeline, creating a prediction interface, testing at least three inputs, and preparing a monitoring plan.
Result: A Logistic Regression model with a StandardScaler preprocessing pipeline was trained and evaluated. The complete pipeline was saved using joblib and loaded for new predictions. Three sample inputs were tested. A monitoring plan was prepared to track prediction quality, input data changes and model performance.
21. Practical 2 viva questions
Q. What is model deployment? Ans. Making a trained model available to accept new data and return predictions.
Q. Why save a model? Ans. So it can be reused without training it again every time.
Q. What is joblib? Ans. A Python library often used to save and load machine-learning objects.
Q. Why save the preprocessing pipeline too? Ans. New data must receive the same transformations used during model training.
Q. What is a prediction interface? Ans. A way for a user or program to provide input and receive a prediction.
Q. What is a REST API? Ans. A web interface that allows applications to communicate using HTTP requests.
Q. What is model monitoring? Ans. Checking model quality and behaviour after deployment.
Q. What is data drift? Ans. A change in the input data distribution compared with the training data.
Q. Why monitor prediction quality? Ans. To detect when the model's performance becomes worse.
Q. Why test three inputs? Ans. To verify that the saved model loads and returns predictions for new records.
Q. What is predict_proba()? Ans. It returns estimated probabilities for each possible class.
Q. Can confidence be treated as certainty? Ans. No. It is a model-estimated probability, not a guarantee.

 22. Common errors and quick fixes
FileNotFoundError for customer_segments.csv – Run create_customer_data.py first. Confirm the outputs folder exists.
FileNotFoundError for saved model – Run Practical 2 training and saving code before loading the pipeline.
ModuleNotFoundError: joblib – Install with python -m pip install joblib, or !pip install joblib in Colab.
Feature names mismatch – The prediction input must contain the same feature names and columns used during training.
PCA or K-Means output changes – Keep random_state=42 and n_init=10 in KMeans.
Colab session reset – A Colab runtime reset clears temporary files. Run the dataset creation and model training/saving cells again, or download the saved files.
23. Final exam checklist
•	☐ Inspect customer data with head(), info() and describe().
•	☐ Select Annual_Income and Spending_Score.
•	☐ Scale the numerical features.
•	☐ Run K-Means for different K values.
•	☐ Plot the elbow curve or calculate silhouette scores.
•	☐ Choose K and visualize the customer clusters.
•	☐ Describe each segment using cluster averages.
•	☐ Apply PCA and visualize principal components.
•	☐ Train and evaluate a classification or regression model.
•	☐ Save the complete model and preprocessing pipeline using joblib.
•	☐ Load the saved pipeline and create a prediction interface or API.
•	☐ Test at least three sample inputs.
•	☐ Explain a monitoring plan for prediction quality, data drift and model performance.
24. One-minute revision
K-Means = groups similar records. Elbow method = helps choose K using inertia. Silhouette score = measures cluster separation.
PCA = reduces dimensions into principal components. Explained variance = how much variation the components retain.
Deployment = save model + load model + accept input + return prediction. Save the complete preprocessing pipeline with the model.
Monitoring = prediction quality + data drift + model performance + request errors.

You have now covered all five sets. Practise the workflow, explain the purpose of each step, and make sure you can run the code yourself.
