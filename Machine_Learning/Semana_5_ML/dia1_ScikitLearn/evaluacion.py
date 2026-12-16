
import pandas as pd

def evaluacionRegresion(yRealR, datosPrediccionR, datosEntrenamientoR):
     datos = {
      "Modelo_Reg": ["LinearRegression", "RandomForestRegressor", "DecisionTreeRegressor", "KNeighborsRegressor"],
      "y_real": yRealR,
      "y_entrenamiento": datosPrediccionR,
      "y_predicción":datosEntrenamientoR
     }
     return pd.DataFrame(datos)

def evaluacionClasificacion(yRealC, datosPrediccionC, datosEntrenamientoC):
     datos = {
      "Modelo_Reg": ["LogisticRegression", "RandomForestClassifier", "DecisionTreeClassifier", "KNeighborsClassifier"],
      "y_real": yRealC,
      "y_entrenamiento": datosPrediccionC,
      "y_predicción":datosEntrenamientoC
     }
     return pd.DataFrame(datos)



