import numpy as np
from neurona import forward

entradas = np.array([[0,0],[0,1],[1,0],[1,1]])
esperados = np.array([0, 1, 1, 0])

rng = np.random.default_rng(1)

# capa oculta: 2 guardias, cada uno escucha 2 entradas
W1 = rng.normal(0, 1, size=(2, 2))
b1 = np.zeros(2)

# capa de salida: el jefe escucha a los 2 guardias
W2 = rng.normal(0, 1, size=2)
b2 = 0.0

tasa = 0.5

for epoca in range(10000):
    error_total = 0

    for x, esperado in zip(entradas, esperados):
        # 1. hacia adelante: guardias y jefe responden
        a = forward(x, W1, b1)
        salida = forward(a, W2, b2)

        # 2. la culpa del jefe (igual que en AND)
        error = salida - esperado
        delta_jefe = error * salida * (1 - salida)

        # 3. la culpa de cada guardia: depende de cuánto le hace caso el jefe
        delta_guardias = delta_jefe * W2 * a * (1 - a)

        # 4. corregir al jefe
        W2 = W2 - tasa * delta_jefe * a
        b2 = b2 - tasa * delta_jefe

        # 5. corregir a los guardias
        W1 = W1 - tasa * np.outer(x, delta_guardias)
        b1 = b1 - tasa * delta_guardias

        error_total += error ** 2

    if epoca % 1000 == 0:
        print("época", epoca, "error total:", error_total)

for x, esperado in zip(entradas, esperados):
    a = forward(x, W1, b1)
    salida = forward(a, W2, b2)
    print(x, "predice:", round(float(salida), 3), "debería dar:", esperado)

print("pesos capa oculta:\n", W1)
print("sesgos capa oculta:", b1)
print("pesos del jefe:", W2, "sesgo del jefe:", b2)