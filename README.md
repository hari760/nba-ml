# NBA Championship Predictor

A machine learning project that uses logistic regression to predict whether an NBA team has championship potential based on key performance statistics.

## Overview

This project implements a logistic regression model from scratch to analyze NBA team statistics and predict championship probability. The model is trained on historical data from NBA championship teams (2004-2024) and uses five key performance metrics to make predictions.

## Features

- **Custom logistic regression implementation** - Built from scratch using NumPy
- **Z-score normalization** - Ensures all features are on the same scale
- **Historical training data** - 20 years of championship team statistics
- **Comprehensive testing** - Includes various team archetypes for validation

## Key Statistics Used

The model analyzes five critical team performance metrics:

1. **Average Points Per Game** - Offensive capability
2. **Average Points Allowed Per Game** - Defensive strength  
3. **Win Percentage** - Overall team success
4. **Field Goal Percentage** - Shooting efficiency
5. **Rebounds Per Game** - Board control and second-chance opportunities

## Project Structure

```
├── getData.py          # Training data with championship/non-championship teams
├── utilityFunctions.py # Core ML functions (sigmoid, normalization, gradient descent)
├── trainModel.py       # Model training and parameter optimization
└── runModel.py         # Testing and prediction interface
```

## How It Works

### 1. Data Preparation (`getData.py`)
- Contains statistics for 20 NBA championship teams (2004-2024)
- Includes 30 non-championship teams for balanced training
- Teams labeled as champions (1) or non-champions (0)

### 2. Model Training (`trainModel.py`)
- Implements gradient descent optimization
- Uses z-score normalization for feature scaling
- Trains for 10,000 iterations with learning rate of 0.1

### 3. Core Functions (`utilityFunctions.py`)
- **`sigmoid(z)`** - Activation function for logistic regression
- **`zscore_normalize_features(X)`** - Feature normalization
- **`compute_gradient_logistic(X, y, w, b)`** - Gradient calculation
- **`gradient_descent(...)`** - Parameter optimization

### 4. Prediction (`runModel.py`)
- Tests model on 10 different team archetypes
- Compares predictions with expected results
- Provides interpretable output with team descriptions

## Usage

### Running the Model

```python
# Train the model
python trainModel.py

# Test predictions
python runModel.py
```

### Making Custom Predictions

```python
from trainModel import run_logistic_regression
from utilityFunctions import sigmoid
import numpy as np

# Get trained parameters
w, b, mu, sigma = run_logistic_regression()

# Your team's stats: [pts_per_game, pts_allowed, win_pct, fg_pct, rebounds]
your_team = [115.2, 106.8, 0.650, 0.475, 44.1]

# Normalize using training data parameters
team_norm = (np.array(your_team) - mu) / sigma

# Get championship probability
probability = sigmoid(np.dot(team_norm, w) + b)
print(f"Championship probability: {probability:.3f}")
```

## Sample Output

```
0.847 1 Strong contender (great offense, solid defense)
0.782 1 Good defensive team (low points allowed)
0.156 0 High-scoring but poor defense team
0.234 0 Mediocre all-around team
0.923 1 Elite balanced team (great record)
0.089 0 Poor offensive team (low scoring)
0.287 0 Solid but not elite team
0.891 1 Championship-level team (elite defense)
0.012 0 Rebuild/tanking team (very poor record)
0.198 0 Above average but not great team
```

## Model Insights

The model learns that championship teams typically have:
- **Strong defense** (low points allowed per game)
- **High win percentage** (consistent success)
- **Balanced offensive production** (efficient scoring)
- **Good rebounding** (controlling possessions)
- **Shooting efficiency** (making shots count)

## Technical Details

- **Algorithm**: Logistic Regression with Gradient Descent
- **Features**: 5 normalized statistical categories
- **Training Set**: 50 teams (20 champions, 30 non-champions)
- **Learning Rate**: 0.1
- **Iterations**: 10,000
- **Normalization**: Z-score standardization

## Requirements

- Python 3.7+
- NumPy
- No external ML libraries (implemented from scratch)

## Installation

1. Clone the repository
2. Ensure NumPy is installed: `pip install numpy`
3. Run the training: `python trainModel.py`
4. Test predictions: `python runModel.py`

