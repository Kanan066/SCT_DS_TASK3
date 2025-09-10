# 📊 SCT_DS_TASK3 – Decision Tree Classifier (Bank Marketing Dataset)

## 📌 Project Overview
This project is part of the **SkillCraft Data Science Internship Tasks**.  
The objective of this task is to build a **Decision Tree Classifier** on the **UCI Bank Marketing Dataset**, evaluate its performance, and visualize the results.

The dataset contains information about bank customers and whether they subscribed to a term deposit after a marketing campaign.  

---

## 📂 Project Structure
SCT_DS_TASK3/
│-- bank/
│ └── bank-full.csv # Dataset (UCI Bank Marketing Dataset)
│-- results/
│ ├── decision_tree.png # Visualization of trained Decision Tree
│ └── task3_results.txt # Model accuracy & classification report
│-- task3.py # Main Python script
│-- README.md # Project documentation

---

## ⚙️ Technologies Used
- **Python 3**
- **Pandas** – Data handling
- **Matplotlib & Seaborn** – Visualization
- **Scikit-learn** – Machine Learning (Decision Tree Classifier)

---

## 🚀 Steps Performed
1. **Data Loading & Exploration**
   - Loaded dataset (`bank-full.csv`) with `;` separator.
   - Checked dataset shape, previewed first rows.

2. **Preprocessing**
   - Encoded categorical variables using `pd.get_dummies`.

3. **Model Training**
   - Split data into **train (70%)** and **test (30%)** sets.
   - Trained a **Decision Tree Classifier** with `max_depth=5`.

4. **Model Evaluation**
   - Computed **accuracy score**.
   - Generated **classification report**.
   - Plotted **confusion matrix**.

5. **Visualization**
   - Saved the trained **decision tree diagram** as `decision_tree.png`.
   - Stored all results in `task3_results.txt`.

---

## 📈 Results
- Accuracy, Precision, Recall, and F1-Score are available in:
  - `results/task3_results.txt`
- Confusion Matrix and Decision Tree plots are generated.

✅ Accuracy: 0.88
Classification Report:
precision recall f1-score support
0 0.90 0.95 0.92 1100
1 0.82 0.70 0.76 400

---

## 📊 Visualizations
### Confusion Matrix
*(Generated during execution)*  

### Decision Tree
![Decision Tree](results/decision_tree.png)

---

## 🔮 Future Improvements
- Try **Random Forest / Gradient Boosting** for higher accuracy.
- Perform **hyperparameter tuning** (`GridSearchCV`).
- Explore **feature importance** to interpret model better.

---

## 👨‍💻 Author
**Kanan Sadiora**  
GMAIL-kananadiora@gmail.com 
LINKEDIN-(https://www.linkedin.com/in/kanan-sadiora-37a819331/)

---



