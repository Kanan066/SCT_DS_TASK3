# -----------------------------
# 📌 Task 03 - Decision Tree Classifier
# Dataset: Bank Marketing Dataset (UCI)
# -----------------------------

# 1. Libraries import
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn import tree

# 2. Load dataset
df = pd.read_csv("C:/Users/kanan/OneDrive/Desktop/skillcraft/SCT_DS_TASK3/bank/bank-full.csv", sep=";", encoding="latin1")

print("✅ Dataset Loaded Successfully!")
print("Shape:", df.shape)
print(df.head())

# 3. Encode categorical variables
df = pd.get_dummies(df, drop_first=True)

# 4. Features (X) and Target (y)
X = df.drop("y_yes", axis=1)
y = df["y_yes"]

# 5. Split dataset (Train/Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 6. Train Decision Tree
model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)

# 7. Predictions
y_pred = model.predict(X_test)

# 8. Model Evaluation
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n✅ Accuracy:", accuracy)
print("\nClassification Report:\n", report)

# -----------------------------
# 📌 Save Results & Plots
# -----------------------------
# Create results folder
base_dir = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(base_dir, "results")
os.makedirs(results_dir, exist_ok=True)

# Save evaluation results to text file
with open(os.path.join(results_dir, "task3_results.txt"), "w") as f:
    f.write(f"Accuracy: {accuracy}\n\n")
    f.write("Classification Report:\n")
    f.write(report)

# Save confusion matrix
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
cm_path = os.path.join(results_dir, "confusion_matrix.png")
plt.savefig(cm_path)
plt.close()

# Save decision tree visualization
plt.figure(figsize=(20, 10))
tree.plot_tree(model, feature_names=X.columns, class_names=["No", "Yes"], filled=True)
dt_path = os.path.join(results_dir, "decision_tree.png")
plt.savefig(dt_path)
plt.close()

print(f"✅ Results saved in: {results_dir}")
