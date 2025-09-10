import numpy as np
from math import sin, cos, pi

# Test functions and their derivatives
def f1(x): return np.exp(x) * np.sin(x)
def f1_prime(x): return np.exp(x) * (np.sin(x) + np.cos(x))
def f1_double_prime(x): return 2*np.exp(x)*np.cos(x)

def f2(x): return np.log(x + 2)
def f2_prime(x): return 1/(x + 2)
def f2_double_prime(x): return -1/(x + 2)**2

def f3(x): return 1/(1 + x**2)
def f3_prime(x): return -2*x/(1 + x**2)**2
def f3_double_prime(x): return (6*x**2 - 2)/(1 + x**2)**3

# Numerical differentiation formulas
def forward_difference(f, x, h): return (f(x + h) - f(x)) / h
def backward_difference(f, x, h): return (f(x) - f(x - h)) / h
def central_difference(f, x, h): return (f(x + h) - f(x - h)) / (2 * h)
def improved_central_difference(f, x, h): return (-f(x + 2*h) + 8*f(x + h) - 8*f(x - h) + f(x - 2*h)) / (12 * h)
def second_derivative(f, x, h): return (f(x + h) - 2*f(x) + f(x - h)) / (h**2)
def improved_second_derivative(f, x, h): return (-f(x + 2*h) + 16*f(x + h) - 30*f(x) + 16*f(x - h) - f(x - 2*h)) / (12 * h**2)

# Interval for evaluating the function
x_points = np.linspace(0, 2*pi, 128, endpoint=False)

# Mean Squared Error calculation
def calculate_mse(method, f, f_true, x_points, h):
    """Calculate the mean squared error for a numerical differentiation method."""
    approx = np.array([method(f, x, h) for x in x_points])
    true = np.array([f_true(x) for x in x_points])
    return np.mean((approx - true)**2)

# Functions and their derivatives
functions = [
    ("f1(x)=e^x*sin(x)", f1, f1_prime, f1_double_prime),
    ("f2(x)=ln(x+2)", f2, f2_prime, f2_double_prime),
    ("f3(x)=1/(1+x^2)", f3, f3_prime, f3_double_prime)
]

# Methods to test
methods = [
    ("Forward", forward_difference),
    ("Backward", backward_difference),
    ("Central", central_difference),
    ("ImprovedCentral", improved_central_difference),
    ("Second", second_derivative),
    ("ImprovedSecond", improved_second_derivative)
]

# Experiment for each function
ks = range(1, 17)  # h = 10^-k

for fname, f, f_prime, f_double_prime in functions:
    print(f"\nResults for {fname}:")
    header = ["k"] + [name for name, _ in methods]
    print("{:<3}".format(header[0]), " ".join(f"{h:<16}" for h in header[1:]))

    for k in ks:
        h = 10**(-k)
        row = [k]
        for name, method in methods:
            # For second derivative methods, use the second derivative ground truth
            if "Second" in name:
                mse = calculate_mse(method, f, f_double_prime, x_points, h)
            else:
                mse = calculate_mse(method, f, f_prime, x_points, h)
            row.append(mse)
        # Print the row with all MSE values
        print(f"{row[0]:<3}", " ".join(f"{val:<16.5e}" for val in row[1:]))