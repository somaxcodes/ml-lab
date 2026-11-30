import numpy as np

print(np.linspace(0, 1, 5))

a = np.array([1, 2, 3, 4])
b = np.array([4, 3, 2, 1])
print(f"a = {a}")
print(f"b = {b}")
print(f"a + b= {a+b}")
print(f"a > b= {a>b}")
print(f"a[a > b]= {a[a>b]}")


print(f"standard dev of [2,4,6,8]= {np.array([2, 4, 6, 8]).std()}")
