
from datasets import tablaDatos, featuresTargets, trainTest
from pipeline import modeloClasificador, entrenamiento_transformPipe, prediccionScorePipe

#Obtención de datos 
dataFrame = tablaDatos()
X, y = featuresTargets(dataFrame)

X_train, X_test, y_train, y_test = trainTest(X, y)

modelo = modeloClasificador()

modeloEntrenado, scoreEntrenamiento = entrenamiento_transformPipe(modelo, X_train, y_train)
modeloPrediccion = prediccionScorePipe(modeloEntrenado, X_test, y_test)

print(f"\nEl score del entrenamiento es: \n {scoreEntrenamiento}")
print(f"\nEl score del Predicción es: \n {modeloPrediccion}")