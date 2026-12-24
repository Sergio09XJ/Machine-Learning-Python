
from datasets import tablaDatos, featuresTargets, trainTest
from pipeline import modeloClasificador, entrenamiento_transformPipe, prediccionScorePipe
from evaluacion import tablaEvaluacion 

#Obtención de datos 
dataFrame = tablaDatos()
X, y = featuresTargets(dataFrame)


X_train, X_test, y_train, y_test = trainTest(X, y)

modelo = modeloClasificador()
modeloEntrenado, scoreEntrenamiento = entrenamiento_transformPipe(modelo, X_train, y_train)

print(f"\nEl score del entrenamiento es: \n {scoreEntrenamiento}")
y_sombrero, score = prediccionScorePipe(modeloEntrenado, X_test, y_test)
print(f"\nEl score del Predicción es: \n {score}")



tabla, matriz = tablaEvaluacion(y_test, y_sombrero)
print(f"La tabla de evaluación es: \n {tabla} ")
print(f"La matriz de confusión es: \n {matriz}")

