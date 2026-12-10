# Red neuronal desde cero

Red neuronal de dos capas escrita con NumPy que reconoce dígitos escritos a
mano. Precisión: 98.1% en datos que nunca vio. (Solo uso scikit-learn para
cargar el conjunto de datos y matplotlib para la gráfica. La red y su
entrenamiento están programados por mí.)

## Qué hice
1. Programé una neurona sola (suma ponderada + sigmoide).
2. Hice que aprendiera la compuerta AND ajustando sus pesos con ejemplos.
3. Comprobé que una neurona sola no puede aprender XOR.
4. Armé una red de 2 capas que sí aprende XOR con backpropagation.
5. Pasé la red a matrices de NumPy para procesar muchos ejemplos a la vez.
6. La entrené con 1,797 imágenes de dígitos escritos a mano (8x8 píxeles).

## Cómo funciona
- **Forward:** los datos entran por un lado y la respuesta sale por el otro.
- **Error:** cuánto se equivocó la red.
- **Backpropagation:** cuando la capa de salida se equivoca, la culpa se va
  repartiendo hacia atrás. Se llama así porque el error viaja de la salida
  hacia las capas anteriores.
- **Época:** una pasada completa por todos los ejemplos de entrenamiento.

La red recibe una imagen (forward) y adivina qué dígito es. Compara su
respuesta con la correcta para medir el error. Luego usa backpropagation para
repartir ese error hacia atrás y ajustar sus pesos un poquito. Repite esto
durante miles de épocas hasta que casi siempre acierta.

## Resultados
- Precisión de entrenamiento: 98.9%
- Precisión en examen: 98.1% (7 fallos de 360 imágenes)
- Errores comunes: confunde dígitos parecidos, por ejemplo 4, 7 y 9

![curva](precision.png)

## Cómo correrlo
```
pip install -r requirements.txt
python red_digitos.py
```

## Qué aprendí
Lo que más me costó cada día fue entender qué estaba programando, no solo
escribir el código, sino ver de forma práctica qué hacía cada línea y por qué.
Poco a poco, al ir de una neurona sola a una red de dos capas, fui entendiendo
cómo funcionan las redes neuronales por dentro.

Lo más valioso fue entender el backpropagation: cómo el error se reparte hacia
atrás para que cada peso sepa cuánto corregirse. Es una idea esencial para mi
carrera, porque casi todos los modelos modernos de IA se entrenan con ella, y
ahora la he visto funcionar con código mío, sin librerías de IA que la
escondieran.

También aprendí que una neurona sola no puede resolver XOR y que hacen falta
capas ocultas, y que dividir los datos en entrenamiento y examen sirve para
comprobar que la red aprende en vez de memorizar.