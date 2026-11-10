import numpy as np
from neurona import sigmoide, forward

entradas = np.array([[0,0],[0,1],[1,0],[1,1]])

# capa oculta
pesos_A, sesgo_A = np.array([20.0, 20.0]), -10.0   # tipo OR
pesos_B, sesgo_B = np.array([20.0, 20.0]), -30.0   # tipo AND

# capa de salida
pesos_S, sesgo_S = np.array([20.0, -20.0]), -10.0

for x in entradas:
    a = forward(x, pesos_A, sesgo_A)
    b = forward(x, pesos_B, sesgo_B)
    salida = forward(np.array([a, b]), pesos_S, sesgo_S)
    print(x, "A:", round(a, 3), "B:", round(b, 3), "salida:", round(salida, 3))