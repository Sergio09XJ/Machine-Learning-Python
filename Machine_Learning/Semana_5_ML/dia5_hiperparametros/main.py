
from datasets import generar_dataset_abandono, targetsFeatures, Split
from preprocesamiento import pipeNum, pipeCater
from modelos import modeloVecinos, modeloBosque, modeloArbolD
from optimizacion import gridFunc
from evaluacion import comparacionEntrenamientoV, comparacionEntrenamientoB, comparacionEntrenamientoA
import pandas as pd


if __name__ == "__main__":
  dataframe = generar_dataset_abandono()
  X, y = targetsFeatures(dataframe)
  X_train, X_test, y_train, y_test = Split(X, y)

  pipeNum = pipeNum()
  pipeCater = pipeCater()

  modeloVecinos = modeloVecinos(pipeNum, pipeCater)
  modeloBosque   = modeloBosque(pipeNum, pipeCater)
  modeloArbolD   = modeloArbolD(pipeNum, pipeCater)


  param_gridVecinos = {
    "modeloKvecinos__n_neighbors" : [1, 3, 5, 10, 20]
  }

  param_gridBosque = {
    "modeloBosque__n_estimators":  [10, 50, 100, 200],
    "modeloBosque__max_depth": [3, 5, 10, None],
  }

  param_gridArbol = {
    "ModeloArbolD__max_depth": [2, 4, 6, 10, None]
  }

  metrica = ["accuracy", "f1"]



  gridVecinos = gridFunc(modeloVecinos, param_gridVecinos, X_train, y_train, metrica)
  gridBosque  = gridFunc(modeloBosque,   param_gridBosque, X_train, y_train, metrica)
  gridArbol   = gridFunc(modeloArbolD,   param_gridArbol, X_train, y_train, metrica)



  comparacionEntrenamientoV(gridVecinos)
  comparacionEntrenamientoB(gridBosque)
  comparacionEntrenamientoA(gridArbol)
