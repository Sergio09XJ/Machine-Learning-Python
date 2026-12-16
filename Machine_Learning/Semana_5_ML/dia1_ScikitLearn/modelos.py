
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.model_selection import train_test_split


def datosRegresiónFiltrados(X_reg, y_reg):
 return  train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

def datosClasificaciónFiltrados(X_clf, y_clf):
 return  train_test_split(X_clf, y_clf, test_size=0.2, random_state=42)


# Instanciamiento --------------------------------------------

#Instanciamiento de modelos Clasificación

def modelosClasificacion(): 
 ClasificadorLogisticaModelo = LogisticRegression()
 ClasificadorBosqueRandomModelo = RandomForestClassifier()
 ClasificadorArbolDescicionModelo = DecisionTreeClassifier()
 ClasificadorKVecinosModelo = KNeighborsClassifier()
 return ClasificadorLogisticaModelo, ClasificadorBosqueRandomModelo, ClasificadorArbolDescicionModelo, ClasificadorKVecinosModelo

#Instanciamiento de modelos Regression
def modelosRegression():
 RegressionLinealModelo = LinearRegression()
 RegressionBosqueRandomModelo = RandomForestRegressor()
 RegressionArbolDescicionModelo = DecisionTreeRegressor()
 RegressionKVecinosModelo = KNeighborsRegressor()
 return RegressionLinealModelo, RegressionBosqueRandomModelo, RegressionArbolDescicionModelo, RegressionKVecinosModelo

# Entrenamiento --------------------------------------------

#Entrenamiento de modelos Regression 
def entrenamientoRegresion(RegressionLinealModelo, RegressionBosqueRandomModelo, RegressionArbolDescicionModelo, RegressionKVecinosModelo, X_train_reg, y_train_reg):
  RegressionLinealModelo.fit(X_train_reg, y_train_reg)
  RegressionBosqueRandomModelo.fit(X_train_reg, y_train_reg)
  RegressionArbolDescicionModelo.fit(X_train_reg, y_train_reg)
  RegressionKVecinosModelo.fit(X_train_reg, y_train_reg)

  #Prueba con datos de entrenamiento Regression

  y_RL_entre  = RegressionLinealModelo.predict(X_train_reg)
  y_RBR_entre = RegressionBosqueRandomModelo.predict(X_train_reg)
  y_RAD_entre = RegressionArbolDescicionModelo.predict(X_train_reg)
  y_RKV_entre = RegressionKVecinosModelo.predict(X_train_reg)
  return y_RL_entre, y_RBR_entre, y_RAD_entre, y_RKV_entre

#Entrenamiento de modelos Clasificación 
def entrenamientoClasificacion(ClasificadorLogisticaModelo, ClasificadorBosqueRandomModelo, ClasificadorArbolDescicionModelo, ClasificadorKVecinosModelo, X_train_clf, y_train_clf): 
  ClasificadorLogisticaModelo.fit(X_train_clf, y_train_clf)
  ClasificadorBosqueRandomModelo.fit(X_train_clf, y_train_clf)
  ClasificadorArbolDescicionModelo.fit(X_train_clf, y_train_clf)
  ClasificadorKVecinosModelo.fit(X_train_clf, y_train_clf)

  #Prueba con datos de entrenamiento Clasificación

  y_CL_entre = ClasificadorLogisticaModelo.predict(X_train_clf)
  y_CBR_entre = ClasificadorBosqueRandomModelo.predict(X_train_clf)
  y_CAD_entre = ClasificadorArbolDescicionModelo.predict(X_train_clf)
  y_CKV_entre = ClasificadorKVecinosModelo.predict(X_train_clf)
  return y_CL_entre, y_CBR_entre, y_CAD_entre, y_CKV_entre

# Predición --------------------------------------------

#Predicción de modelos Regression 
def prediccionRegression(RegressionLinealModelo, RegressionBosqueRandomModelo, RegressionArbolDescicionModelo, RegressionKVecinosModelo, X_test_reg):
  y_RL_test = RegressionLinealModelo.predict(X_test_reg)
  y_RBR_test = RegressionBosqueRandomModelo.predict(X_test_reg)
  y_RAD_test = RegressionArbolDescicionModelo.predict(X_test_reg)
  y_RKV_test =RegressionKVecinosModelo.predict(X_test_reg)
  return y_RL_test, y_RBR_test, y_RAD_test, y_RKV_test

#Predicción de modelos Clasificación 
def prediccionClasificación(ClasificadorLogisticaModelo, ClasificadorBosqueRandomModelo, ClasificadorArbolDescicionModelo, ClasificadorKVecinosModelo, X_test_clf):
  y_CL_test = ClasificadorLogisticaModelo.predict(X_test_clf)
  y_CBR_test = ClasificadorBosqueRandomModelo.predict(X_test_clf)
  y_CAD_test = ClasificadorArbolDescicionModelo.predict(X_test_clf)
  y_CKV_test = ClasificadorKVecinosModelo.predict(X_test_clf)
  return y_CL_test, y_CBR_test, y_CAD_test, y_CKV_test

