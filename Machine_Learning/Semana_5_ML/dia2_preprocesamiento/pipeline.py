from preprocesamiento import valoresCategoricos, valoresNumericos, preprocesamientofuncion
from sklearn.linear_model import LogisticRegression
from datasets import datosAusar
from sklearn.pipeline import Pipeline




def creaciónModelolineal():

    num_pipe = valoresNumericos()
    categ_pipe = valoresCategoricos()
    preprocesamiento = preprocesamientofuncion(num_pipe, categ_pipe)

    return Pipeline([
     ("prep", preprocesamiento),   
     ("modeloLineal", LogisticRegression()) 
    ])


def entrenamiento_transform(modeloPipeline, X_train, y_train):
     modeloPipeline.fit(X_train, y_train)
     return modeloPipeline, modeloPipeline.score(X_train, y_train)

def prediccionScore(modeloPipeline, X_test, y_test): 
    return modeloPipeline.score(X_test, y_test)


