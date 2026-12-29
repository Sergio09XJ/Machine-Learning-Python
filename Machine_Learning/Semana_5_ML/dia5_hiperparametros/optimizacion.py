
from sklearn.model_selection import GridSearchCV

def gridFunc(modelo_pipe, modelo_param, X_train, y_train, metricas):
 grid = GridSearchCV(
    estimator=modelo_pipe,
    param_grid=modelo_param,
    cv=5,
    scoring=metricas,
    refit="f1",
    return_train_score=True, 
 )
 return grid.fit(X_train, y_train)



    