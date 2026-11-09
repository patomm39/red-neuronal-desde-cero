import numpy as np

def sigmoide(z):
    return 1 / (1 + np.exp(-z))

def forward(entradas, pesos, sesgo):
    z = np.dot(entradas, pesos) + sesgo
    return sigmoide(z)

if __name__ == "__main__":
    entradas = np.array([1, 0])
    pesos = np.array([5, -0.3])
    sesgo = 0.1

    print(forward(entradas, pesos, sesgo))