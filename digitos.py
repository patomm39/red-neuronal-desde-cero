from sklearn.datasets import load_digits

datos = load_digits()
X = datos.data / 16.0      # píxeles de 0 a 16, los dejamos entre 0 y 1
y = datos.target           # el dígito correcto (0 a 9)

print("forma de X:", X.shape)
print("forma de y:", y.shape)
print("primer dígito, correcto:", y[0])
print(datos.images[0].round(0))   # la imagen 8x8 del primer dígito