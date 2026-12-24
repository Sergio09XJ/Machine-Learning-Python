
from datasets import generar_dataset_abandono, targetsFeatures, Split
from modelos import modeloLineal, modeloBosque, modeloArbolD, entrenamiento, prediccion
from preprocesamiento import pipeNum, pipeCater
from evaluacion import tablaEvaluacion
from visualizaciones import tablaComparativa

pipeNum = pipeNum()
pipeCater = pipeCater()

MarcoDatos = generar_dataset_abandono()

X, y = targetsFeatures(MarcoDatos)
X_train, X_test, y_train, y_test = Split(X, y)

modeloLineal = modeloLineal(pipeNum, pipeCater)
modeloBosque = modeloBosque(pipeNum, pipeCater)
modeloArbolD = modeloArbolD(pipeNum, pipeCater)

modeloLineal = entrenamiento(modeloLineal, X_train, y_train)
modeloBosque = entrenamiento(modeloBosque, X_train, y_train)
modeloArbolD = entrenamiento(modeloArbolD, X_train, y_train)

scoreL = modeloLineal.score(X_train, y_train)
scoreB = modeloBosque.score(X_train, y_train)
scoreA = modeloArbolD.score(X_train, y_train)

y_somb_lineal = prediccion(modeloLineal, X_test)
y_somb_bosque = prediccion(modeloBosque, X_test)
y_somb_arbol  = prediccion(modeloArbolD, X_test)


print(f"Con un score en entrenamiento Lineal de: \n {scoreL}")
print(f"Con un score en prediccion Lineal de: \n {modeloLineal.score(X_test, y_test)}")

print(f"Con un score en entrenamiento Bosque de: \n {scoreB}")
print(f"Con un score en prediccion Bosque de: \n {modeloBosque.score(X_test, y_test)}")

print(f"Con un score en entrenamiento Arbol de: \n {scoreA}")
print(f"Con un score en prediccion Arbol de: \n {modeloArbolD.score(X_test, y_test)}")

dataframe, cmL, cmB, cmA = tablaEvaluacion(y_test, y_somb_lineal, y_somb_bosque, y_somb_arbol)

print(f"El dataframe con las metricas es: \n {dataframe}")

print(f"Matriz Lineal \n {cmL}")
print(f"Matriz Bosque \n {cmB}")
print(f"Matriz Arbol  \n {cmA}")

tablaComparativa(dataframe)