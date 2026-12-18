import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def  datosAusar(): 
   data = {
    "edad": [22, 35, 45, np.nan, 28, 52, 31, 40, np.nan, 26],
    "ingresos": [12000, 25000, 40000, 18000, np.nan,
                 55000, 22000, 35000, 15000, 19000],
    "ciudad": ["CDMX", "Monterrey", "CDMX", "Puebla", "Monterrey",
               "Puebla", "CDMX", np.nan, "Puebla", "Monterrey"],
    "tipo_cliente": ["Nuevo", "Frecuente", "Frecuente", "Nuevo",
                     "Nuevo", "Frecuente", "Nuevo", "Frecuente",
                     np.nan, "Nuevo"],
    "compra": [0, 1, 1, 0, 0, 1, 0, 1, 0, 0]
   }
   return  pd.DataFrame(data)

def  featuresTarget(dataframe):
     X = dataframe.drop(columns="compra")
     y = dataframe["compra"]
     return  train_test_split(X, y, test_size=0.2, random_state=42)