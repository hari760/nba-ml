
from getData import getData
import copy, math
import numpy as np
from utilityFunctions import sigmoid
from utilityFunctions import zscore_normalize_features
from utilityFunctions import compute_gradient_logistic
from utilityFunctions import gradient_descent




(X_train,y_train) = getData()

def run_logistic_regression(): 
    w_tmp  = np.zeros_like(X_train[0])
    b_tmp  = 0.
    alph = 0.1
    iters = 10000
    X_norm,mu,sigma = zscore_normalize_features(X_train)

    w_out, b_out= gradient_descent(X_norm, y_train, w_tmp, b_tmp, alph, iters) 
    print(f"\nupdated parameters: w:{w_out}, b:{b_out}")
    return w_out,b_out,mu,sigma



