from sympy import *

x = symbols('x')

# Function
f = 9 + sin(x + 9) + cos(x + 9)

f1 = diff(f, x)
print("f'(x) =", f1)

f2 = diff(f, x, 2)
print("f''(x) =", f2)