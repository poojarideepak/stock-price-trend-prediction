# Stock Price Direction Prediction Using Machine Learning

## Project Overview

This project uses machine learning to classify the next trading day's stock price direction as **UP (1)** or **DOWN (0)**. It is a learning project that explores historical stock data and compares classification algorithms.

A Streamlit application is used to enter stock details and display the model's predicted direction.

> **Disclaimer:** This project is for educational purposes only. Its predictions are not financial advice and should not be used as the sole basis for investment decisions.

## Dataset

The notebook loads `PRACTICE_STOCK_synthetic.csv`.

- **Rows:** 2,600
- **Original columns:** 7
- **Date range:** 1 January 2015 to 18 December 2024
- **Symbol in the supplied dataset:** `PRACTICE`

| Column | Description |
|---|---|
| `Date` | Trading date |
| `Symbol` | Stock symbol/name in the dataset |
| `Open` | Opening price |
| `High` | Highest price during the trading day |
| `Low` | Lowest price during the trading day |
| `Close` | Closing price |
| `Volume` | Number of shares traded |
| `target` | Next trading day's direction: `1` = UP, `0` = DOWN |

The target is created in the notebook using the next row's closing price:

```python
df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
```

The dataset contains 1,304 DOWN labels and 1,296 UP labels.

## Features Used

The notebook starts with the date and market columns, then extracts three date features:

- `Open`
- `High`
- `Low`
- `Close`
- `Volume`
- `Year`
- `Month`
- `Day`

`Date` is converted into `Year`, `Month`, and `Day` before model training. `target` is the output label and is not used as an input feature.

## Technologies Used

- Python
- Jupyter Notebook
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- joblib
- Streamlit

## Project Workflow

1. Load the stock dataset using pandas.
2. Inspect the dataset using `head()`, `info()`, and `describe()`.
3. Check missing values and duplicate rows.
4. Create the binary target from the next trading day's closing price.
5. Explore the data using charts, including target distribution, boxplots, scatterplots, and a correlation heatmap.
6. Separate the input features (`X`) and target (`y`).
7. Split the data into training and testing sets.
8. Extract `Year`, `Month`, and `Day` from `Date`.
9. Train and compare classification models.
10. Evaluate the models using accuracy, precision, recall, and F1-score.
11. Save the selected model with joblib.
12. Load the saved model in the Streamlit application.

## Machine Learning Models

The notebook compares:

- **Logistic Regression:** A classification algorithm that estimates the probability of a class.
- **Decision Tree Classifier:** Predicts a class by following decision rules based on feature values.
- **Random Forest Classifier:** Combines predictions from multiple decision trees.

## Results

The following values are from the notebook's model comparison output:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.517 | 0.517 | 1.000 | 0.682 |
| Random Forest | 0.610 | 0.625 | 0.613 | 0.619 |
| Decision Tree | 0.513 | 0.555 | 0.301 | 0.390 |

The notebook selects Logistic Regression because it has the highest F1-score in this comparison. However, its classification report shows that it predicted the UP class for every test example: DOWN recall is 0.00 and UP recall is 1.00. Therefore, its F1-score should not be interpreted as balanced performance.

Random Forest has the highest accuracy in this comparison (0.610) and gives more balanced UP/DOWN predictions. The notebook's train/test accuracy output reports Random Forest training accuracy of 1.000 and test accuracy of 0.610, which indicates overfitting.

## Streamlit Application

The application accepts these inputs:

- Open price
- High price
- Low price
- Close price
- Volume
- Stock date

The date is used to obtain `Year`, `Month`, and `Day`. The input feature names and their order must match the features used when fitting the saved model.

The app displays one of the following:
- **Predicted Stock Trend: UP**
- **Predicted Stock Trend: DOWN**

## Run the Project

### 1. Install the required packages

Open Anaconda Prompt or a terminal and run:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib
```

### 2. Open the notebook

Open `stock_predict (5).ipynb` in Jupyter Notebook and run the cells in order. Make sure the CSV file is in the location used by the `pd.read_csv()` line, or update that path to the location of your dataset.

### 3. Save the trained model

The notebook saves the selected model using joblib. Make sure the saved model file is placed at the path used in `app.py`.

Example:

```python
import joblib

joblib.dump(best_model, "stock_model.pkl")
```

### 4. Run the Streamlit application

Open Anaconda Prompt, move to the folder containing `app.py`, and run:

```bash
streamlit run app.py
```

## Project Files

A suggested GitHub repository structure is:

```text
Stock-Price-Direction-Prediction/
│
├── app/
│   ├── app.py
│   └── stock_model.pkl
│
├── stock_predict.ipynb
├── PRACTICE_STOCK_synthetic.csv
├── README.md
└── requirements.txt
```

Only upload the dataset if you have permission to share it. Do not upload private data or credentials.

## Limitations

- The dataset is identified as synthetic practice stock data, so results may not represent real market behaviour.
- The model predicts only a binary direction, not the future stock price or size of the price movement.
- Market behaviour can change over time, and historical patterns may not continue.
- The notebook's Logistic Regression model predicts only UP on the test set, so its class-wise performance is weak.
- Random Forest shows a large gap between training and test accuracy, indicating overfitting.
- The result depends on the quality and structure of the input data.

## Future Improvements

- Test the model on verified real historical stock data.
- Use a chronological train/test split to evaluate future-period performance.
- Improve feature engineering using technical indicators such as moving averages and RSI.
- Tune model parameters and evaluate class-wise performance.
- Add more evaluation visualisations and test the application with unseen examples.

## Author

**Student Name:** [Your Name]  
**Course:** BCA  
**College:** [Your College Name]  
**Project Guide:** [Guide Name]
