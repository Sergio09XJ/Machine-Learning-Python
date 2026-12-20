from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from datasets import 
from preprocesamiento import valoresNumericosPipe, valoresCategoricosPipe, preprocesamientoFunc

def modeloClasificador(): 
     
     valNum = valoresNumericosPipe()
     valCat = valoresCategoricosPipe()

     return Pipeline([("preprocesamiento",  preprocesamientoFunc(valNum, valCat)),
                      ("modeloBosque", RandomForestClassifier(n_estimators=100, random_state=42))
                     ])
    


def entrenamiento_transformPipe(modeloPipeline, X_train, y_train):
     modeloPipeline.fit(X_train, y_train)
     return modeloPipeline, modeloPipeline.score(X_train, y_train)

def prediccionScorePipe(modeloPipeline, X_test, y_test): 
    return modeloPipeline.score(X_test, y_test)
