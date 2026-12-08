# Linear Regression

A hands-on implementation of Linear Regression, built to understand the algorithm from its mathematical foundations to its practical application.

## Overview

This project is part of my journey into Machine Learning. The goal is to develop a deeper understanding of Linear Regression by exploring how the algorithm works internally, rather than treating it as a black-box model.

The core Linear Regression algorithm is implemented from scratch using **NumPy**. Supporting libraries are used for data manipulation, preprocessing, and visualization.

The project currently uses the **California Housing dataset** to explore the main stages of a regression workflow: data exploration, preprocessing, model training, and evaluation.

## Project Objectives

- Understand the mathematical foundations of Linear Regression.
- Implement the model and Gradient Descent from scratch.
- Explore common data preprocessing techniques.
- Organize the workflow into reusable modules.
- Evaluate model performance using numerical metrics and visualizations.
- Build a foundation for exploring more advanced regression techniques.

## Workflow and Topics

### 1. Exploratory Data Analysis

The EDA module contains tools for exploring the dataset before model training:

- Inspecting dataset structure and feature types.
- Checking for missing values and duplicate observations.
- Calculating descriptive statistics such as mean, median, mode, variance, and standard deviation.
- Exploring feature relationships and correlations.
- Visualizing distributions and relationships using histograms, boxplots, scatter plots, and correlation heatmaps.

### 2. Data Preprocessing

The preprocessing module contains functions for preparing data for training:

- **Train-test splitting:** Separating features and target values into training and test sets.
- **Missing-value handling:** Functions for removing rows with missing values or filling numeric missing values using mean or median.
- **Categorical encoding:** One-Hot Encoding and Ordinal Encoding.
- **Feature scaling:** Standardization using `StandardScaler` and normalization using `MinMaxScaler`.

The encoding and scaling implementations fit their transformations on the training data and apply the fitted transformations to the test data.

### 3. Linear Regression from Scratch

The core model is implemented using NumPy rather than a pre-built Linear Regression estimator.

The implementation covers:

- Initializing weights and bias.
- Generating predictions.
- Calculating Mean Squared Error (MSE).
- Computing gradients with respect to weights and bias.
- Updating parameters using Gradient Descent.
- Tracking training loss across epochs.

The model minimizes Mean Squared Error:

\[
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

### 4. Model Evaluation

The evaluation metrics module currently provides:

- **Mean Squared Error (MSE)**
- **Root Mean Squared Error (RMSE)**
- **Mean Absolute Error (MAE)**
- **R-squared (R²)**

Each metric can be calculated independently, or the `evaluate_model()` function can return all four metrics together.

### 5. Model Visualization

Model evaluation visualizations are separate from EDA visualizations. The evaluation visualization module currently provides:

- Training Loss Curve
- Actual vs. Predicted Values
- Residual Plot
- Residual Distribution

These plots help examine optimization progress, prediction errors, and patterns in the residuals.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical computation and the from-scratch model implementation |
| Pandas | Data loading and manipulation |
| Scikit-learn | Train-test splitting, categorical encoding, and feature scaling |
| Matplotlib | Data and model visualization |
| Seaborn | Statistical data visualization |
| Jupyter Notebook | Experimentation and exploration |

## Project Structure

The project uses a `src`-based package layout, with separate modules for data handling, EDA, preprocessing, model implementation, evaluation, and pipeline orchestration.

```text
LinearRegression/
│
├── data/
│   └── housing.csv
│
├── notebooks/
│   ├── 1flr.ipynb
│   └── linear_regression_1.py.url
│
├── src/
│   └── linear_regression/
│       ├── data/
│       │   ├── data_loader.py
│       │   ├── data_checker.py
│       │   └── test_data.py
│       │
│       ├── eda/
│       │   ├── correlation.py
│       │   ├── statistics.py
│       │   └── visualization.py
│       │
│       ├── preprocessing/
│       │   ├── splitting.py
│       │   ├── missing_data.py
│       │   ├── encoding.py
│       │   └── scaling.py
│       │
│       ├── models/
│       │   └── linear_regression.py
│       │
│       ├── evaluation/
│       │   ├── metrics.py
│       │   └── visualization.py
│       │
│       └── pipeline/
│           └── train_pipeline.py
│
├── .gitignore
└── README.md
```

### Module Responsibilities

| Module | Responsibility |
|---|---|
| `data/` | Loading the dataset and checking basic data quality. |
| `eda/` | Descriptive statistics and exploratory data visualizations. |
| `preprocessing/` | Splitting data, handling missing values, encoding categorical features, and scaling features. |
| `models/` | The custom Linear Regression implementation and Gradient Descent. |
| `evaluation/` | Regression metrics and model evaluation plots. |
| `pipeline/` | Coordinating data preparation, model training, and prediction. |

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/shannuu/LinearRegression.git
cd LinearRegression
```

### 2. Install dependencies

The project currently does not include a `requirements.txt` file. Install the libraries used by the project with:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
```

### 3. Configure the Python path

Because the package is inside the `src` directory, configure Python to include that directory when running the project from the repository root.

**Windows PowerShell:**

```powershell
$env:PYTHONPATH = "$PWD\src"
```

**macOS / Linux:**

```bash
export PYTHONPATH="$PWD/src"
```

## Running the Project

From the repository root, run the training pipeline as a Python module:

```bash
python -m linear_regression.pipeline.train_pipeline
```

The current pipeline script loads `data/housing.csv`, trains the model, calculates evaluation metrics, and displays the four model evaluation plots.

The training function, `run_training_pipeline()`, returns a results dictionary containing:

- Learned weights and bias.
- The fitted encoder and scaler.
- Actual test target values.
- Predictions for the test set.
- Training loss history.

The evaluation functions can also be used individually to calculate a selected metric or display a selected plot. The current pipeline script itself runs its configured evaluation and visualization steps when executed.

## Future Improvements

This project is an ongoing learning exercise. Planned improvements include:

- **Preprocessing improvements:** Use training-set-fitted imputers and apply them consistently to the test set; improve handling of missing categorical values.
- **Feature selection:** Explore methods for identifying relevant features and reducing unnecessary model complexity.
- **Statistical model selection:** Implement Adjusted R², AIC, and BIC.
- **Ridge Regression:** Implement L2 regularization.
- **Lasso Regression:** Implement L1 regularization and explore its relationship with feature selection.
- **Polynomial Regression:** Explore nonlinear relationships between features and the target.
- **Model comparison:** Compare regression approaches using consistent data splits and evaluation metrics.
- **Testing and documentation:** Add unit tests and expand usage examples.

## A Note on the Project

This project is primarily a learning and implementation exercise, not a production-ready machine learning library.

The focus is on understanding what happens behind the scenes: from the mathematical operations and optimization process to preprocessing decisions, predictions, and model evaluation.

*One algorithm at a time, building a stronger foundation in Machine Learning.*
