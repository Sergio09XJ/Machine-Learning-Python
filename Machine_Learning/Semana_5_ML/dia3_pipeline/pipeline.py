from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier


from preprocesamiento import valNumericosPipe, valoresCategoricosPipe, preprocesamientoFunc

def modeloClasificador(): 
     
     valNum = valNumericosPipe()
     valCat = valoresCategoricosPipe()

     return Pipeline([("preprocesamiento",  preprocesamientoFunc(valNum, valCat)),
                      ("modeloBosque", RandomForestClassifier( n_estimators=100,
                                                               max_depth=5,              # Evita que memorice todo el train
                                                               class_weight="balanced",  # Da más peso a la clase 1 (abandono)
                                                               random_state=42,))
                                                            ])
    


def entrenamiento_transformPipe(modeloPipeline, X_train, y_train):
     modeloPipeline.fit(X_train, y_train)
     return modeloPipeline, modeloPipeline.score(X_train, y_train)

def prediccionScorePipe(modeloPipeline, X_test, y_test): 
    return modeloPipeline.predict(X_test), modeloPipeline.score(X_test, y_test) 
