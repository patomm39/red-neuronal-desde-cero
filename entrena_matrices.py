import numpy as np
from neurona import forward

X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0, 1, 1, 0])

rng = np.random.default_rng(1)
W1 = rng.normal(0, 1, size=(2, 2))
b1 = np.zeros(2)
W2 = rng.normal(0, 1, size=2)
b2 = 0.0

tasa = 0.5

for epoca in range(10000):
    # 1. hacia adelante, los 4 casos a la vez
    A = forward(X, W1, b1)
    S = forward(A, W2, b2)

    # 2. la culpa del jefe, para los 4 casos
    error = S - y
    delta_S = error * S * (1 - S)

    # 3. la culpa de cada guardia, para los 4 casos
    delta_A = np.outer(delta_S, W2) * A * (1 - A)

    # 4. corregir (se suman las correcciones de los 4 casos)
    W2 = W2 - tasa * (A.T @ delta_S)
    b2 = b2 - tasa * delta_S.sum()
    W1 = W1 - tasa * (X.T @ delta_A)
    b1 = b1 - tasa * delta_A.sum(axis=0)

    if epoca % 1000 == 0:
        print("época", epoca, "error total:", np.sum(error ** 2))

print("predicciones:", forward(forward(X, W1, b1), W2, b2).round(3))