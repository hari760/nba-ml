import numpy as np
from trainModel import run_logistic_regression
from utilityFunctions import sigmoid

def test_model(example,w,b):

    return sigmoid(np.dot(example,w)+b)

test_teams = [
    # Strong contender team - likely champion
    [116.8, 104.2, 0.720, 0.485, 45.2],  # Expected: Champion (1)
    
    # Good defensive team
    [108.3, 98.5, 0.683, 0.467, 43.8],   # Expected: Champion (1)
    
    # High-scoring but poor defense
    [122.1, 118.7, 0.512, 0.478, 42.1],  # Expected: Non-champion (0)
    
    # Mediocre all-around team
    [104.6, 106.8, 0.476, 0.455, 41.9],  # Expected: Non-champion (0)
    
    # Elite balanced team
    [114.2, 101.8, 0.744, 0.481, 44.7],  # Expected: Champion (1)
    
    # Poor offensive team
    [96.8, 103.2, 0.390, 0.441, 40.5],   # Expected: Non-champion (0)
    
    # Solid team but not elite
    [109.4, 107.1, 0.598, 0.463, 43.2],  # Expected: Non-champion (0)
    
    # Championship-level team
    [113.9, 100.4, 0.756, 0.475, 45.1],  # Expected: Champion (1)
    
    # Rebuild/tanking team
    [98.2, 112.4, 0.317, 0.438, 39.8],   # Expected: Non-champion (0)
    
    # Above average but not great
    [107.8, 109.3, 0.537, 0.459, 42.6]   # Expected: Non-champion (0)
]

team_descriptions = [
    "Strong contender (great offense, solid defense)",
    "Good defensive team (low points allowed)", 
    "High-scoring but poor defense team",
    "Mediocre all-around team",
    "Elite balanced team (great record)",
    "Poor offensive team (low scoring)",
    "Solid but not elite team", 
    "Championship-level team (elite defense)",
    "Rebuild/tanking team (very poor record)",
    "Above average but not great team"
]


# Expected results (what we think the model should predict)
expected_results = [1, 1, 0, 0, 1, 0, 0, 1, 0, 0]
w,b,mu,sigma = run_logistic_regression()

X_test = np.array(test_teams)
m,n = y=X_test.shape
X_norm = (X_test-mu)/sigma
y_expected = np.array(expected_results)

for i in range(m):
    print(test_model(X_norm[i],w,b),end = ' ')
    print(y_expected[i],end=' ')
    print(team_descriptions[i])
