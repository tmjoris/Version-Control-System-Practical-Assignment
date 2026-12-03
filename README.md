# VERSION CONTROL SYSTEM PRACTICAL ASSIGNMENT

## Introduction:
This Practical Assignment emphasizes the application of version control concepts in the development and evaluation of machine learning models. The assignment is designed to enhance students’ practical understanding of collaborative software development, effective use of Git and GitHub workflows, and systematic model evaluation techniques.

Through this project, students will demonstrate their ability to clone, run, modify, and manage machine learning code using a version control system. The assignment also introduces learners to the key differences between centralized/local and distributed version control systems, enabling them to appreciate modern collaborative development practices.

Additionally, students will implement and compare multiple machine learning models using a common dataset, evaluate their performance using appropriate metrics, and present their findings through clear documentation. This practical exercise builds essential skills in teamwork, version control, experimentation, and technical reporting, preparing students for real-world software development and data science projects.

This project aims to compare 9 popular machine learning classifiers and 7 regressors type machine learning models and measure their performance against neural network models to find out which machine learning model performs better. Since the dataset used is related to supply chain important parameters are identified and the machine learning models are trained with the dataset for detection of fraud transactions, late delivery of orders, sales revenue and quantity of products which customer orders. The machine learning classifiers used in this project are Logistic Regression, Linear Discriminant Analysis, Gaussian Naive Bayes, Support Vector Machines, k - Nearest Neighbors, Random Forest classification, Extra Trees classification, Extreme Gradient Boosting, Decision Tree classification for fraud detection and to predict late delivery on the basis accuracy, recall score and F1 score. The regression models used are Lasso, Ridge, Light Gradient boosting, Random Forest regression, Extreme Gradient Boosting regression, Decision Tree Regression, and Linear Regression to predict sales and quantity of the products required which are compared with mean absolute error (MAE) and root mean square error (RMSE).

## Data Collection
The dataset used in this project is maintained transparently with the Creative Commons 4.0 license by Fabian Constante, Fernando Silva, and António Pereira through the Mendeley data repository. The dataset consists of roughly 180k transactions from supply chains used by the company DataCo Global for 3 years. The dataset can be downloaded from:
https://data.mendeley.com/datasets/8gx2fvg2k6/5

## Project Setup & Repository Structure

### Setup & Running the Notebooks
1. **Clone the repository and install dependencies:**
   ```bash
   git clone [https://github.com/tmjoris/Version-Control-System-Practical-Assignment.git](https://github.com/tmjoris/Version-Control-System-Practical-Assignment.git)
   cd Version-Control-System-Practical-Assignment
   pip install -r requirements.txt
   ```
2. **Download and prepare the dataset (`data/DataCoSupplyChainDataset.csv`):**
   ```bash
   python src/prepare_data.py
   ```
3. **Execute the modeling notebooks:**
   * **Traditional Classification & Regression:** `comparison-of-classification-regression-rnn.ipynb`
   * **Deep Learning (MLP Neural Networks):** `neural_networks.ipynb`

### Where to Find Results & CI Workflows
* **Generated Result CSVs (`results/`):**
  * `results/fraud_results.csv` & `results/late_delivery_results.csv` — Traditional ML classifier metrics.
  * `results/regression_model_comparison.csv` — Traditional ML regressor metrics (`Test MAE` & `Test RMSE`).
  * `results/nn_classification_results.csv` & `results/nn_regression_results.csv` — Multi-Layer Perceptron (MLP) Neural Network metrics.
* **GitHub Actions CI (`.github/workflows/`):**
  * Automated workflows execute the notebooks on pull requests and pushes to `main` to verify reproducibility and output generation.

---

## Model Benchmarking: Traditional ML vs. Neural Networks (MLP)

To evaluate whether deep learning outperforms classical tabular algorithms on the **DataCo Global Supply Chain Dataset** (180,519 transactions), Multi-Layer Perceptron (MLP) Neural Networks were benchmarked against 9 classification models and 7 regression models across four core supply chain prediction tasks.

---

### 1. Classification Results

#### Task A: Suspected Fraud Detection
Because `SUSPECTED_FRAUD` accounts for only ~2.25% of orders, uncalibrated tree models default to predicting the majority class (inflating accuracy to ~97.7% with near-zero recall). Using class-weighted training, the **Neural Network (MLP)** achieved the highest overall **F1-score (`0.1916`)** with strong recall (`0.7623`) and `85.53%` accuracy, outperforming Logistic Regression and SVM (`0.1500` F1).

| Model | Accuracy | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| **Neural Network (MLP)** | **0.8553** | 0.7623 | **0.1916** |
| Logistic Regression | 0.7577 | **0.9507** | 0.1500 |
| Support Vector Machine (SVM) | 0.7583 | 0.9483 | 0.1500 |
| Gaussian Naive Bayes | 0.7564 | **0.9507** | 0.1494 |
| Decision Tree | 0.9593 | 0.0961 | 0.0960 |
| K-Nearest Neighbors (k-NN) | 0.9745 | 0.0160 | 0.0274 |
| Random Forest | 0.9754 | 0.0025 | 0.0045 |
| Linear Discriminant Analysis (LDA) | 0.9758 | 0.0012 | 0.0023 |
| Extra Trees | 0.9757 | 0.0000 | 0.0000 |
| Extreme Gradient Boosting (XGBoost) | **0.9775** | 0.0000 | 0.0000 |

#### Task B: Late Delivery Risk Prediction
On balanced binary classification (`Late_delivery_risk`), the **Neural Network (MLP)** achieved the highest overall **Accuracy (`0.7162`)**, edging out XGBoost (`0.7111`). However, bagging ensembles (**Extra Trees** and **Random Forest**) achieved higher **F1-scores (`0.7091` and `0.7078`)** by capturing more late shipments (higher recall).

| Model | Accuracy | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| **Neural Network (MLP)** | **0.7162** | 0.5826 | 0.6925 |
| Extreme Gradient Boosting (XGBoost) | 0.7111 | 0.5786 | 0.6964 |
| Random Forest | 0.6902 | 0.6548 | 0.7078 |
| Linear Discriminant Analysis (LDA) | 0.6825 | 0.5821 | 0.6775 |
| Support Vector Machine (SVM) | 0.6821 | 0.5826 | 0.6774 |
| Logistic Regression | 0.6816 | 0.5851 | 0.6780 |
| Extra Trees | 0.6772 | 0.6866 | **0.7091** |
| Decision Tree | 0.6472 | **0.6881** | 0.6909 |
| K-Nearest Neighbors (k-NN) | 0.6406 | 0.6862 | 0.6863 |
| Gaussian Naive Bayes | 0.4336 | 0.0440 | 0.0817 |

---

### 2. Regression Results

#### Task C: Sales Revenue Prediction (`Sales`)
The **Neural Network (MLP)** achieved substantially lower error (`$6.20` MAE, `$8.68` RMSE) than the traditional regression suite (`$37.75` MAE for Random Forest).

| Model | Test MAE | Test RMSE |
| :--- | :---: | :---: |
| **Neural Network (MLP)** | **6.2008** | **8.6761** |
| Random Forest | 37.7510 | 63.0196 |
| Decision Tree | 37.9318 | 63.7324 |
| Extreme Gradient Boosting (XGBoost) | 38.6014 | 63.0195 |
| Lasso Regression | 39.1988 | 64.0570 |
| Light Gradient Boosting (LightGBM) | 39.2310 | 64.4188 |
| Ridge Regression | 41.5825 | 64.5425 |
| Linear Regression | 41.9377 | 64.9292 |

#### Task D: Order Item Quantity Prediction (`Order Item Quantity`)
For predicting discrete integer order quantities (`1`–`5` units), **tree-based models outperformed the Neural Network** across both error metrics, led by **Random Forest (`0.6705` MAE, `1.0552` RMSE)**. The Neural Network outperformed all linear baselines.

| Model | Test MAE | Test RMSE |
| :--- | :---: | :---: |
| **Random Forest** | **0.6705** | **1.0552** |
| Decision Tree | 0.6760 | 1.0666 |
| Extreme Gradient Boosting (XGBoost) | 0.6854 | 1.0608 |
| Light Gradient Boosting (LightGBM) | 0.6927 | 1.0628 |
| **Neural Network (MLP)** | **0.7119** | **1.0667** |
| Ridge Regression | 0.7384 | 1.0804 |
| Linear Regression | 0.7449 | 1.0877 |
| Lasso Regression | 0.9837 | 1.2029 |

---

### 3. Key Takeaways & Methodological Notes

1. **Tabular Tree Ensembles vs. Neural Networks:** On structured tabular data with discrete or rule-based boundaries (such as integer `Order Item Quantity` and `Late_delivery_risk` F1-score), tree ensembles (**Random Forest**, **Extra Trees**, **XGBoost**) match or outperform MLPs while requiring minimal feature scaling.
2. **Smooth Continuous Multiplicative Relationships:** MLPs excel when approximating smooth continuous interactions—such as `Sales` revenue, which follows a continuous relationship across unit price, quantity, and discount rate.
3. **Evaluation & Pipeline Differences:**
   * **Sample Size:** Traditional regressors were evaluated on a 50,000-row sample (`random_state=42`), whereas the Neural Networks trained on the full 180,519-row dataset (80/20 train/test split).
   * **Feature Availability in `Sales`:** The Neural Network retained non-leaking item pricing/quantity inputs (`Product Price`, `Order Item Quantity`, `Order Item Discount Rate`), enabling near-exact revenue reconstruction (`$6.20` MAE), whereas the traditional regression pipeline excluded those item-level pricing drivers (`$37.75` MAE).
   * **Class Imbalance Handling:** For Fraud Detection, inverse-frequency class weights enabled the MLP to achieve the highest F1-score (`0.1916`), whereas default-threshold tree ensembles prioritized overall accuracy at the expense of zero fraud recall.
