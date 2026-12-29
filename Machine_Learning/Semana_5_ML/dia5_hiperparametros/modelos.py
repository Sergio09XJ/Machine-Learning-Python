
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from preprocesamiento import  transformacion


def modeloVecinos(pipeNum, pipeCater): 

    return Pipeline([
                      ("preprocesamiento",  transformacion(pipeNum, pipeCater)),
                      ("modeloKvecinos", KNeighborsClassifier())
                    ])

def modeloBosque(pipeNum, pipeCater): 

    return Pipeline([
                      ("preprocesamiento",  transformacion(pipeNum, pipeCater)),
                      ("modeloBosque", RandomForestClassifier(random_state=42))
                    ])

                    

def modeloArbolD(pipeNum, pipeCater): 

    return Pipeline([
                      ("preprocesamiento",  transformacion(pipeNum, pipeCater)),
                      ("ModeloArbolD", DecisionTreeClassifier(random_state=42))
                    ])

def entrenamiento(modelo, X_train, y_train): 
    return modelo.fit(X_train, y_train) 

def prediccion(modelo, X_test): 
    return modelo.predict(X_test) 


    