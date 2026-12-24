from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import pandas as pd



def tablaEvaluacion(y_test, y_pred_lineal, y_pred_bosque, y_pred_arbol): 
           
    cmLineal = confusion_matrix(y_test, y_pred_lineal)
    cmBosque = confusion_matrix(y_test, y_pred_bosque)
    cmArbol = confusion_matrix(y_test, y_pred_arbol)

    tablaValuacion = pd.DataFrame({
            "Score" : [accuracy_score(y_test, y_pred_lineal), 
                       accuracy_score(y_test, y_pred_bosque),
                       accuracy_score(y_test, y_pred_arbol)],

            "Precision" : [precision_score(y_test, y_pred_lineal), 
                           precision_score(y_test, y_pred_bosque), 
                           precision_score(y_test, y_pred_arbol)], 

            "Recall" : [recall_score(y_test, y_pred_lineal), 
                        recall_score(y_test, y_pred_bosque), 
                        recall_score(y_test, y_pred_arbol)], 

            "f1" : [ f1_score(y_test, y_pred_lineal),  
                     f1_score(y_test, y_pred_bosque),  
                    f1_score(y_test, y_pred_arbol)], 
    },
      index = ["M. Lineal", "M. Bosque", "M. Arbol"]
    )
    return tablaValuacion, cmLineal, cmBosque, cmArbol



