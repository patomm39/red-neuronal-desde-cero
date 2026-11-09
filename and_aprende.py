import numpy as np
from neurona import sigmoide, forward

entradas = np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1],
])

esperados = np.array([0,0,0,1])

pesos = np.array([0.0, 0.0])
sesgo = 0.0

for x, esperado in zip(entradas, esperados):
    salida = forward(x, pesos,  sesgo)   
    print(x, "predice:", salida, "debería dar:", esperado)

