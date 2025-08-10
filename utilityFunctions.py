import numpy as np
import copy, math


def sigmoid(z):
        """
        Compute the sigmoid of z
        
        Arguments:
        z -- A scalar or numpy array of any size
        
        Returns:
        s -- sigmoid(z)
        """
        # Clip z to prevent overflow
        
        s = 1 / (1 + np.exp(-z))
    
        return s

def zscore_normalize_features(X):
    """
    computes  X, zcore normalized by column
    
    Args:
    X (ndarray (m,n))     : input data, m examples, n features
    
    Returns:
    X_norm (ndarray (m,n)): input normalized by column
    mu (ndarray (n,))     : mean of each feature
    sigma (ndarray (n,))  : standard deviation of each feature
    """
    # find the mean of each column/feature
    mu     = np.mean(X, axis=0)                 # mu will have shape (n,)
    # find the standard deviation of each column/feature
    sigma  = np.std(X, axis=0)                  # sigma will have shape (n,)
    # element-wise, subtract mu for that column from each example, divide by std for that column
    X_norm = (X - mu) / sigma      

    return (X_norm,mu,sigma)

def compute_gradient_logistic(X, y, w, b): 
    """
    Computes the gradient for logistic regression 

    Args:
    X (ndarray (m,n): Data, m examples with n features
    y (ndarray (m,)): target values
    w (ndarray (n,)): model parameters  
    b (scalar)      : model parameter
    Returns
    dj_dw (ndarray (n,)): The gradient of the cost w.r.t. the parameters w. 
    dj_db (scalar)      : The gradient of the cost w.r.t. the parameter b. 
    """
    m,n = X.shape
    dj_dw = np.zeros((n,))                           #(n,)
    dj_db = 0.

    for i in range(m):
        f_wb_i = sigmoid(np.dot(X[i],w) + b)          #(n,)(n,)=scalar
        err_i  = f_wb_i  - y[i]                       #scalar
        for j in range(n):
            dj_dw[j] = dj_dw[j] + err_i * X[i,j]      #scalar
        dj_db = dj_db + err_i
    dj_dw = dj_dw/m                                   #(n,)
    dj_db = dj_db/m                                   #scalar
        
    return dj_db, dj_dw  



def gradient_descent(X, y, w_in, b_in, alpha, num_iters): 
    """
    Performs batch gradient descent
    
    Args:
    X (ndarray (m,n)   : Data, m examples with n features
    y (ndarray (m,))   : target values
    w_in (ndarray (n,)): Initial values of model parameters  
    b_in (scalar)      : Initial values of model parameter
    alpha (float)      : Learning rate
    num_iters (scalar) : number of iterations to run gradient descent
    
    Returns:
    w (ndarray (n,))   : Updated values of parameters
    b (scalar)         : Updated value of parameter 
    """
    # An array to store cost J and w's at each iteration primarily for graphing later
    w = copy.deepcopy(w_in)  #avoid modifying global w within function
    b = b_in
    
    for i in range(num_iters):
        # Calculate the gradient and update the parameters
        dj_db, dj_dw = compute_gradient_logistic(X, y, w, b)   

        # Update Parameters using w, b, alpha and gradient
        w = w - alpha * dj_dw               
        b = b - alpha * dj_db               
    
        # Save cost J at each iteration
    
        
    return w, b