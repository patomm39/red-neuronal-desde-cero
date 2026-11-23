import numpy as np
from neurona import forward

X = np.array([[0,0],[0,1],[1,0],[1,1]])   # los 4 casos a la vez
y = np.array([0, 1, 1, 0])

rng = np.random.default_rng(1)
W1 = rng.normal(0, 1, size=(2, 2))
b1 = np.zeros(2)
W2 = rng.normal(0, 1, size=2)
b2 = 0.0

A = forward(X, W1, b1)       # lo que dicen los guardias, para los 4 casos
S = forward(A, W2, b2)       # lo que decide el jefe, para los 4 casos

print("forma de X:", X.shape)
print("forma de A:", A.shape)
print("forma de S:", S.shape)
print(S)