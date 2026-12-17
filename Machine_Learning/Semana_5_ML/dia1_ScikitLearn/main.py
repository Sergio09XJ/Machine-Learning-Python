from modelos import datosClasificaciónFiltrados, datosRegresiónFiltrados, modelosClasificacion, modelosRegression, entrenamientoRegresion, entrenamientoClasificacion, prediccionRegression, prediccionClasificación
from datasets import datosRegression, datosClasificacion
from evaluacion import evaluacionRegresion, evaluacionClasificacion, scoreRegresion, scoreClasificacion

#División de datos en Train y Test

X_reg, y_reg = datosRegression()
X_clf, y_clf = datosClasificacion()

X_train_reg, X_test_reg, y_train_reg, y_test_reg = datosRegresiónFiltrados(X_reg, y_reg)
X_train_clf, X_test_clf, y_train_clf, y_test_clf = datosClasificaciónFiltrados(X_clf, y_clf)

#Creación de Modelos
ClasificadorLogisticaModelo, ClasificadorBosqueRandomModelo, ClasificadorArbolDescicionModelo, ClasificadorKVecinosModelo = modelosClasificacion()
RegressionLinealModelo, RegressionBosqueRandomModelo, RegressionArbolDescicionModelo, RegressionKVecinosModelo =  modelosRegression()

#Entrenamiento de modelos 
y_RL_entre, y_RBR_entre, y_RAD_entre, y_RKV_entre = entrenamientoRegresion(RegressionLinealModelo, RegressionBosqueRandomModelo, RegressionArbolDescicionModelo, RegressionKVecinosModelo, X_train_reg, y_train_reg) 
y_CL_entre, y_CBR_entre, y_CAD_entre, y_CKV_entre = entrenamientoClasificacion(ClasificadorLogisticaModelo, ClasificadorBosqueRandomModelo, ClasificadorArbolDescicionModelo, ClasificadorKVecinosModelo, X_train_clf, y_train_clf)

y_listaEntrenamientoRegresion = [y_RL_entre, y_RBR_entre, y_RAD_entre, y_RKV_entre]
y_listaEntrenamientoClasificacion = [y_CL_entre, y_CBR_entre, y_CAD_entre, y_CKV_entre]

#Predicción de Modelos 
y_RL_test, y_RBR_test, y_RAD_test, y_RKV_test = prediccionRegression(RegressionLinealModelo, RegressionBosqueRandomModelo, RegressionArbolDescicionModelo, RegressionKVecinosModelo, X_test_reg)
y_CL_test, y_CBR_test, y_CAD_test, y_CKV_test = prediccionClasificación(ClasificadorLogisticaModelo, ClasificadorBosqueRandomModelo, ClasificadorArbolDescicionModelo, ClasificadorKVecinosModelo, X_test_clf)

y_listaTestRegresion = [y_RL_test, y_RBR_test, y_RAD_test, y_RKV_test]
y_listaTestClasificacion = [y_CL_test, y_CBR_test, y_CAD_test, y_CKV_test]


dataframeRegresion     = evaluacionRegresion(y_test_reg, y_listaTestRegresion)
dataframeClasificacion = evaluacionClasificacion(y_test_clf, y_listaTestClasificacion)

print(f"\nMostramos la evaluación de la Regresión: \n {dataframeRegresion}")
print(f"\nMostramos la evaluación de la Clasifiación: \n {dataframeClasificacion}")

dataFrameScoreRegresion = scoreRegresion(RegressionLinealModelo, RegressionBosqueRandomModelo, RegressionArbolDescicionModelo, RegressionKVecinosModelo, X_train_reg, X_test_reg, y_train_reg, y_test_reg)
dataframeClasificacion  = scoreClasificacion(ClasificadorLogisticaModelo, ClasificadorBosqueRandomModelo, ClasificadorArbolDescicionModelo, ClasificadorKVecinosModelo, X_train_clf, X_test_clf, y_train_clf, y_test_clf)

print(f"\nMostramos el score de la Regresión: \n {dataFrameScoreRegresion}")
print(f"\nMostramos el score de la Clasifiación: \n {dataframeClasificacion}")