1. ¿Cuál es la diferencia entre un parámetro y un hiperparámetro?
- Un parámetros son los valores de la función de optimización que se modifican en cada epoca para disminuir el error 
  Un hiperparámetro son los valores que uno puede modificar en la instancía del modelo para configurar a este. 
2. ¿Qué sucede si un árbol tiene demasiada profundidad?
- Puede causar overfitting ya que crece sin limite. 
3. ¿Qué sucede cuando aumentas n_estimators?
- Aunmenta la cantidad de árboles en el modelo de bosque, esto hace que tarde mas el entrenamiento y predicción. 
4. ¿Qué efecto tiene K sobre KNN?
- Demasiado, es la cantidad de vecinos con los que se promediara, si son pocos es muy sensible(overfitting) 
5. ¿Qué función cumple el Learning Rate?
- La de modificar el tamaño y los saltos al buscar el mínimo del gradiente en la función. 
6. ¿Qué problema resuelve GridSearchCV?
- Encontrar la configuración mas precisa de los hiperparámetros en base al modelo y los datos a usar. 
7. ¿Por qué no debes utilizar los datos de prueba para seleccionar hiperparámetros?
- Porque los datos de prueba son como su nombre lo dice, la prueba para verifica que el modelo generaliza bien
  Modificalos se hace en entrenamiento y test, que estan hechos para afinar el modelo. 
8. ¿Por qué GridSearchCV debe recibir el Pipeline completo y no solamente el modelo?
- GSCV repite el preprocesamiento para cada fold, esto evita el dataleakage y permite modificar los hiperparámetros en cada prepro. de forma automatica. 