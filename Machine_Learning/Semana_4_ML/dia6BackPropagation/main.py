from entrenamiento import fordward, backward, desensoGradiente
from visualizaciones import EvolucionPerdida, EvoluciónParametros



# Datos de entrada de la Neurona: 
X = [1, 2, 3, 4, 5]
y = [3, 5, 7, 9, 11]

#Parametros  de la neurona: 
w_1 = 0.5
b_1 = 0.2

w_2 = 0.8
b_2 = 0.1

alpha = 0.01
epoch = 100

#Aplicación de la Red neuronal
print(f"Parametros iniciales: \n {w_1, b_1, w_2, b_2}")

def redNeuronal(X, y, w_1, b_1, w_2, b_2, alpha, epoch):
  gradiente = []
  lossEvo = []
  y_primero = []
  for i in range(epoch): 
   z_1, a_1, z_2, y_sombrero = fordward(w_1, w_2, b_1, b_2, X)
   if i == 0: 
    y_primero = y_sombrero
   gradiente, loss = backward(z_1, a_1, z_2, y_sombrero, w_1, b_1, w_2, b_2, y, X)
   lossEvo.append(loss)
   w_1, b_1, w_2, b_2 = desensoGradiente(w_2, b_2, w_1, b_1, alpha, gradiente)
   z_1, a_1, z_2, y_sombrero = fordward(w_1, w_2, b_1, b_2, X)
  return lossEvo, y_sombrero, y_primero, w_1, b_1, w_2, b_2, 

#Mostramos los datos de la evolución 
lossEvo, y_sombrero, y_primero, w_1, b_1, w_2, b_2 = redNeuronal(X, y, w_1, b_1, w_2, b_2, alpha, epoch)
print(f"Parametros finales: \n {round(w_1,3), round(b_1,3), round(w_2,3), round(b_2,3)}")

lossEvo = [round(i, 10) for i in lossEvo]

print(f"\nLa evolución del error es \n Loss inicial: {lossEvo[0]} \n Loss final: {lossEvo[len(lossEvo) - 1]}")

print(f"\nLa evolución de la perdida de error es: \n {lossEvo}")

#Mostramos las graficas de la perdida y los valores. 
EvolucionPerdida(lossEvo)
EvoluciónParametros(X, y, y_sombrero, y_primero)



