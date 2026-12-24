
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from preprocesamiento import  transformacion


def modeloLineal(pipeNum, pipeCater): 

    return Pipeline([
                      ("preprocesamiento",  transformacion(pipeNum, pipeCater)),
                      ("modeloLineal", LogisticRegression(max_iter=1000))
                    ])

def modeloBosque(pipeNum, pipeCater): 

    return Pipeline([
                      ("preprocesamiento",  transformacion(pipeNum, pipeCater)),
                      ("modeloBosque", RandomForestClassifier(n_estimators=100, random_state=42))
                    ])

                    

def modeloArbolD(pipeNum, pipeCater): 

    return Pipeline([
                      ("preprocesamiento",  transformacion(pipeNum, pipeCater)),
                      ("ModeloArbolD", LogisticRegression(random_state=42))
                    ])

def entrenamiento(modelo, X_train, y_train): 
    return modelo.fit(X_train, y_train) 

def prediccion(modelo, X_test): 
    return modelo.predict(X_test) 