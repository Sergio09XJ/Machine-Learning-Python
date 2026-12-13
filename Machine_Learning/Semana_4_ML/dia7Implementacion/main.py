from modelo_sklearn import entrenamientoSklearn, prediccionSklearn, regresionLinealSklearn
from modelo_propio import RegresionLinealGD
from sklearn.model_selection import train_test_split
from visualizaciones import ComparacionPredicciones, EvolucionPerdida
import numpy as np



X = np.array([
    [1.0, 2.0, 1.0], [2.0, 1.0, 3.0], [3.0, 4.0, 2.0], [4.0, 2.0, 5.0], [5.0, 5.0, 1.0],
    [6.0, 3.0, 4.0], [7.0, 6.0, 3.0], [8.0, 2.0, 6.0], [9.0, 4.0, 2.0], [10.0, 5.0, 5.0],
    [1.5, 3.0, 2.0], [2.5, 5.0, 4.0], [3.5, 1.0, 1.0], [4.5, 6.0, 3.0], [5.5, 2.0, 5.0],
    [6.5, 4.0, 1.0], [7.5, 1.0, 4.0], [8.5, 5.0, 2.0], [9.5, 3.0, 6.0], [10.0, 1.0, 2.0],
    [1.2, 4.5, 3.0], [2.2, 2.5, 1.0], [3.2, 5.5, 5.0], [4.2, 3.5, 2.0], [5.2, 1.5, 4.0],
    [6.2, 6.0, 2.0], [7.2, 3.0, 6.0], [8.2, 4.5, 1.0], [9.2, 2.0, 3.0], [9.8, 5.5, 4.0],
    [1.8, 1.5, 4.0], [2.8, 6.0, 2.0], [3.8, 2.5, 3.0], [4.8, 4.0, 6.0], [5.8, 6.0, 1.0],
    [6.8, 2.0, 5.0], [7.8, 5.0, 3.0], [8.8, 1.5, 2.0], [9.4, 6.0, 5.0], [10.0, 3.0, 1.0]
])

y = np.array([
    11.6,  6.9, 21.2, 11.4, 30.1,
    20.3, 34.7, 17.9, 33.2, 33.8,
    14.6, 20.4, 13.1, 29.4, 14.6,
    29.6, 16.4, 35.6, 24.4, 24.6,
    17.5, 15.8, 22.0, 21.8, 13.5,
    34.5, 19.8, 34.8, 24.7, 36.9,
     6.8, 27.7, 15.8, 18.5, 35.2,
    17.2, 32.7, 23.7, 36.4, 33.1
])


# 1. División de datos (sin stratify porque es regresión)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Construcción del modelo (sin espacios al inicio)
modelo_propio = RegresionLinealGD()
modelo_sklearn = regresionLinealSklearn()

# 3. Entrenamiento del modelo
evoLoss = []
_, evoLoss = modelo_propio.Entrenamiento(X_train, y_train)
entrenamientoSklearn(modelo_sklearn, X_train, y_train)

# 4. Predicción del modelo
prediccionPropio = modelo_propio.Prediccion(X_test)
prediccionSklearn = prediccionSklearn(modelo_sklearn, X_test)

print(f"Las predicciones del modelo propio son: {prediccionPropio}")
print(f"Las predicciones del modelo sklearn son: {prediccionSklearn}")

ComparacionPredicciones(y_test, prediccionPropio, prediccionSklearn)

EvolucionPerdida(evoLoss)