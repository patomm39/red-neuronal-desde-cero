import numpy as np
from sklearn.datasets import load_digits
from neurona import forward

datos = load_digits()
X = datos.data / 16.0
y = datos.target

# la respuesta correcta como fila de 10 números: un 1 en la posición del dígito
Y = np.eye(10)[y]

# separar 80% para entrenar y 20% para examinar
rng = np.random.default_rng(1)
orden = rng.permutation(len(X))
corte = int(0.8 * len(X))
X_ent, Y_ent, y_ent = X[orden[:corte]], Y[orden[:corte]], y[orden[:corte]]
X_test, y_test = X[orden[corte:]], y[orden[corte:]]

# la red: 64 entradas, 32 neuronas ocultas, 10 salidas
W1 = rng.normal(0, 0.3, size=(64, 32))
b1 = np.zeros(32)
W2 = rng.normal(0, 0.3, size=(32, 10))
b2 = np.zeros(10)

print("W1:", W1.shape, "W2:", W2.shape)

tasa = 2.0
n = len(X_ent)

def precision(X_, y_):
    S_ = forward(forward(X_, W1, b1), W2, b2)
    return np.mean(S_.argmax(axis=1) == y_)

historial = []
for epoca in range(3000):
    A = forward(X_ent, W1, b1)
    S = forward(A, W2, b2)

    error = S - Y_ent
    delta_S = error * S * (1 - S)
    delta_A = (delta_S @ W2.T) * A * (1 - A)

    W2 = W2 - tasa * (A.T @ delta_S) / n
    b2 = b2 - tasa * delta_S.mean(axis=0)
    W1 = W1 - tasa * (X_ent.T @ delta_A) / n
    b1 = b1 - tasa * delta_A.mean(axis=0)

    if epoca % 300 == 0:
        print("época", epoca, "precisión entrenamiento:", round(precision(X_ent, y_ent), 3))

    if epoca % 100 == 0:
        historial.append(precision(X_ent, y_ent))

print("precisión en el examen (datos que nunca vio):", round(precision(X_test, y_test), 3))
S_test = forward(forward(X_test, W1, b1), W2, b2)
predichos = S_test.argmax(axis=1)
fallos = np.where(predichos != y_test)[0]

print("fallos:", len(fallos), "de", len(y_test))
for i in fallos:
    print("era un", y_test[i], "y la red dijo", predichos[i])

import matplotlib.pyplot as plt

plt.plot(range(0, 3000, 100), historial)
plt.xlabel("época")
plt.ylabel("precisión en entrenamiento")
plt.title("Mi red aprendiendo dígitos")
plt.savefig("precision.png")