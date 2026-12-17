
import pandas as pd

def evaluacionRegresion(yRealR, datosPrediccionR):
     datos = {
      #"Modelo_Reg": ["LinearRegression", "RandomForestRegressor", "DecisionTreeRegressor", "KNeighborsRegressor"],
      "y_real": yRealR,
      "y_predicciónLineal":datosPrediccionR[0],
      "y_predicciónRandom":datosPrediccionR[1],
      "y_predicciónTree":datosPrediccionR[2],
      "y_predicciónKNeighbors":datosPrediccionR[3]
     }
     return pd.DataFrame(datos)

def evaluacionClasificacion(yRealC, datosPrediccionC):
     datos = {
      #"Modelo_Reg": ["LogisticRegression", "RandomForestClassifier", "DecisionTreeClassifier", "KNeighborsClassifier"],
      "y_real": yRealC,
      "y_predicciónLineal":datosPrediccionC[0],
      "y_predicciónRandom":datosPrediccionC[1],
      "y_predicciónTree":datosPrediccionC[2],
      "y_predicciónKNeighbors":datosPrediccionC[3]
     }
     return pd.DataFrame(datos)


def scoreRegresion(modelolineal, modeloBosque, modeloArbol, modeloVecinos, X_train, X_test, y_train, y_test):
     datos = {
      "Modelo_Reg": ["LinearRegression", "RandomForestRegressor", "DecisionTreeRegressor", "KNeighborsRegressor"],
      "Score_Train": [modelolineal.score(X_train, y_train), modeloBosque.score(X_train, y_train), modeloArbol.score(X_train, y_train), modeloVecinos.score(X_train, y_train)],
      "Score_Test": [modelolineal.score(X_test, y_test), modeloBosque.score(X_test, y_test), modeloArbol.score(X_test, y_test), modeloVecinos.score(X_test, y_test)]
     }
     return pd.DataFrame(datos)

def scoreClasificacion(modelolineal, modeloBosque, modeloArbol, modeloVecinos, X_train, X_test, y_train, y_test):
     datos = {
      "Modelo_Reg": ["LogisticRegression", "RandomForestClassifier", "DecisionTreeClassifier", "KNeighborsClassifier"],
      "Score_Train": [modelolineal.score(X_train, y_train), modeloBosque.score(X_train, y_train), modeloArbol.score(X_train, y_train), modeloVecinos.score(X_train, y_train)],
      "Score_Test": [modelolineal.score(X_test, y_test), modeloBosque.score(X_test, y_test), modeloArbol.score(X_test, y_test), modeloVecinos.score(X_test, y_test)]
     }
     return pd.DataFrame(datos)


