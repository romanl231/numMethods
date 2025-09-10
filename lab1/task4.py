import numpy as np
from math import sin, cos, pi

# Function
def f(x): 
    return 9 + sin(x + 9) + cos(x + 9)

# True derivatives
def f_true_derivative(x):
    return cos(x + 9) - sin(x + 9)

def f_true_second_derivative(x):
    return -sin(x + 9) - cos(x + 9)

# Numerical formulas
def forward_difference(f, x, h): 
    return (f(x + h) - f(x)) / h

def backward_difference(f, x, h): 
    return (f(x) - f(x - h)) / h

def central_difference(f, x, h): 
    return (f(x + h) - f(x - h)) / (2 * h)

def improved_central_difference(f, x, h): 
    return (-f(x + 2*h) + 8*f(x + h) - 8*f(x - h) + f(x - 2*h)) / (12 * h)

# Second derivative formulas
def second_derivative(f, x, h):
    return (f(x + h) - 2*f(x) + f(x - h)) / (h**2)

def improved_second_derivative(f, x, h): 
    return (-f(x + 2*h) + 16*f(x + h) - 30*f(x) + 16*f(x - h) - f(x - 2*h)) / (12 * h**2)

# Interval
x_points = np.linspace(0, 2*pi, 128, endpoint=False)

# MSE calculation
def calculate_mse(method, f, f_true, x_points, h):
    approx = np.array([method(f, x, h) for x in x_points])
    true = np.array([f_true(x) for x in x_points])
    return np.mean((approx - true)**2)

# All methods
methods = [
    (forward_difference, f_true_derivative),
    (backward_difference, f_true_derivative),
    (central_difference, f_true_derivative),
    (improved_central_difference, f_true_derivative),
    (second_derivative, f_true_second_derivative),
    (improved_second_derivative, f_true_second_derivative)
]

# Experiment
ks = range(1, 17)
results = []

for k in ks:
    h = 10**(-k)
    row = [k]
    for method, f_true in methods:
        mse = calculate_mse(method, f, f_true, x_points, h)
        row.append(mse)
    results.append(row)

# Convert to NumPy array for pretty printing
results = np.array(results)

# Print header
header = ["k", "Forward", "Backward", "Central", "ImprovedCentral", "Second", "ImprovedSecond"]
print("{:<3} {:<12} {:<12} {:<12} {:<16} {:<12} {:<16}".format(*header))

# Print rows
for row in results:
    print("{:<3} ".format(int(row[0])) + " ".join(f"{val:<12.5e}" for val in row[1:]))