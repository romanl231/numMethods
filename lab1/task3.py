import numpy as np
from math import sin, cos, pi

# Function
def f(x): 
    return 9 + sin(x + 9) + cos(x + 9)

# True derivative
def f_true_derivative(x):
    return cos(x + 9) - sin(x + 9)

# Numerical formulas
def forward_difference(f, x, h): 
    return (f(x + h) - f(x)) / h

def backward_difference(f, x, h): 
    return (f(x) - f(x - h)) / h

def central_difference(f, x, h): 
    return (f(x + h) - f(x - h)) / (2 * h)

def improved_central_difference(f, x, h): 
    return (-f(x + 2*h) + 8*f(x + h) - 8*f(x - h) + f(x - 2*h)) / (12 * h)

# Interval and points
x_points = np.linspace(0, 2*pi, 128, endpoint=False)
h = 1

# MSE calculation
def calculate_mse(method, f, f_true, x_points, h):
    approx = np.array([method(f, x, h) for x in x_points])
    true = np.array([f_true(x) for x in x_points])
    mse = np.mean((approx - true)**2)
    return mse

# List of methods
methods = [forward_difference, backward_difference, central_difference, improved_central_difference]

# Compute MSE for all methods
for method in methods:
    mse = calculate_mse(method, f, f_true_derivative, x_points, h)
    print(f"{method.__name__}: MSE = {mse}")
    
