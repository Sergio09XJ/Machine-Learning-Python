from modelo_sklearn import entrenamientoSklearn, prediccionSklearn, regresionLinealSklearn
from modelo_propio import RegresionLinealGD
from sklearn.model_selection import train_test_split

import numpy as np

X = np.array([
    [1.0, 2.0, 1.0],
    [2.0, 1.0, 3.0],
    [3.0, 4.0, 2.0],
    [4.0, 2.0, 5.0],
    [5.0, 5.0, 1.0],
    [6.0, 3.0, 4.0],
    [7.0, 6.0, 3.0],
    [8.0, 2.0, 6.0],
    [9.0, 4.0, 2.0],
    [10.0, 5.0, 5.0]
])

y = np.array([11.6, 6.9, 21.2, 11.4, 30.1, 20.3, 34.7, 17.9, 33.2, 33.8])


# División de datos. 
X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42, stratify=y)


#Construcción del modelo -----------------
 modelo_propio = RegresionLinealGD()
 modelo_sklearn = regresionLinealSklearn()

# Entrenamiento del modelo ----------------
 modelo_propio.Entrenamiento(X_train, y_train)
 modelo_sklearn.entrenamientoSklearn(X_train, y_train)

#Predicción del modelo --------------------
prediccionPropio = modelo_propio.Prediccion(X_test)
prediccionSklearn = modelo_sklearn.prediccionSklearn(modelo_sklearn, X_test)

print(f"Las predicción del modelo propio son: {prediccionPropio}")
print(f"Las predicción del modelo sklearn son: {prediccionSklearn}")