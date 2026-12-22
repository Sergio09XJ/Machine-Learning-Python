from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import pandas as pd



def tablaEvaluacion(y_test, y_pred): 
    
    acc = accuracy_score(y_test, y_pred)        
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    tablaValuacion = pd.DataFrame([{
            "Score" : acc, 
            "Precision" : prec, 
            "Recall" : rec, 
            "f1" : f1, 
    }])
    return tablaValuacion, cm



