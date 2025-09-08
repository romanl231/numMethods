from math import sin, cos, pi

# Function parameters
def f(x): 
    return 9 + sin(x + 9) + cos(x + 9)

x = pi     # point where we calculate derivatives
h = 0.001   # step size

# First derivative formulas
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


# Results output
print(f"Forward difference (1st derivative): {forward_difference(f, x, h)}")
print(f"Backward difference (1st derivative): {backward_difference(f, x, h)}")
print(f"Central difference (1st derivative): {central_difference(f, x, h)}")
print(f"Improved central difference (1st derivative): {improved_central_difference(f, x, h)}")
print(f"Central difference (2nd derivative): {second_derivative(f, x, h)}")
print(f"Improved central difference (2nd derivative): {improved_second_derivative(f, x, h)}")