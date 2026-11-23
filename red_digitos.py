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