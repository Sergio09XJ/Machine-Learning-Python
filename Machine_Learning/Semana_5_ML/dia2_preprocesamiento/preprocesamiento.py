
from datasets import datosAusar
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

dataframe = datosAusar()
"""
print(dataframe)
print(dataframe.info())
print(dataframe.select_dtypes(include="number").columns)
print(dataframe.select_dtypes(include="str").columns)
print(dataframe.isna().sum())
"""

def valoresNumericos(): 
      return  Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
               ])

def valoresCategoricos(): 
           return Pipeline ([
                     ("impute", SimpleImputer(strategy="most_frequent")),
                     ("encoder", OneHotEncoder(handle_unknown="ignore"))
                    ])

def preprocesamientofuncion(num_pipe, categ_pipe):
   cols_num = ["edad", "ingresos"]
   cols_cat = ["ciudad", "tipo_cliente"] 
   return ColumnTransformer([
          ("num", num_pipe, cols_num),
          ("cat", categ_pipe, cols_cat)
          ])