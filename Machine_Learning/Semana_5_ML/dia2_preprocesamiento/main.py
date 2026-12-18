from datasets import datosAusar, featuresTarget
from pipeline import entrenamiento_transform, prediccionScore, creaciónModelolineal

dataframe = datosAusar()
X_train, X_test, y_train, y_test = featuresTarget(dataframe)
print(f"La Longitud de X_train es: {len(X_train)}")
print(f"La Longitud de X_test es: {len(X_test)}")

modelo = creaciónModelolineal()

modeloPipeline, score = entrenamiento_transform(modelo, X_train, y_train)

print(f"El score del modelo en entrenamiento es: {score}")
print(f"El score del modelo en predicción es: {prediccionScore(modeloPipeline, X_test, y_test)}")

print(X_test.assign(real=y_test, pred=modeloPipeline.predict(X_test)))