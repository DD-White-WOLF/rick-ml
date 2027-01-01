# Rick ML — Housing Value Prediction

An end-to-end machine learning application for
predicting historical California housing values.

## Features

- Linear Regression and Random Forest
- Automated data preprocessing
- Missing value imputation
- One-hot encoding
- Model evaluation using MAE, RMSE and R²
- Model serialization
- Interactive Streamlit interface
- Feature importance visualization

## Model Performance

| Model | R² | MAE | RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.6401 | 51372.67 | 70156.12 |
| Random Forest | 0.8217 | 32183.95 | 49382.51 |

Results are from the baseline model comparison.


## Installation

Download housing.csv from:
https://github.com/ageron/handson-ml/blob/master/datasets/housing/housing.csv

Place it in the project folder.

```bash
pip install -r requirements.txt
python pipeline_train.py
python -m streamlit run app.py
```

## Limitations

- Uses historical California housing data.
- Not intended for current property valuations.

## Application Demo

### Prediction 1
![Prediction 1](prediction-1.png)

### Prediction 2
![Prediction 2](prediction-2.png)

## Author

Durniber Debnath
