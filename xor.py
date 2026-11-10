import numpy as np
from neurona import sigmoide, forward

entradas = np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1],
])

esperados = np.array([0, 1, 1, 0])

pesos = np.array([0.0, 0.0])
sesgo = 0.0

tasa = 0.5

for epoca in range(10000):
    error_total = 0

    for x, esperado in zip(entradas, esperados):
        salida = forward(x, pesos, sesgo)
        error = salida - esperado
        pendiente = error * salida * (1 - salida)

        pesos = pesos - tasa * pendiente * x
        sesgo = sesgo - tasa * pendiente

        error_total += error ** 2

    if epoca % 1000 == 0:
        print("época", epoca, "error total:", error_total)

print("pesos:", pesos, "sesgo:", sesgo)

for x, esperado in zip(entradas, esperados):
    print(x, "predice:", forward(x, pesos, sesgo), "debería dar:", esperado)

