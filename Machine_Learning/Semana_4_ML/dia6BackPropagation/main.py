from entrenamiento import fordward, backward, desensoGradiente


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
def redNeuronal(X, y, w_1, b_1, w_2, b_2, alpha, epoch):
  gradiente = []
  lossEvo = []
  for i in range(epoch): 
   z_1, a_1, z_2, y_sombrero = fordward(w_1, w_2, b_1, b_2, X)
   gradiente, loss = backward(z_1, a_1, z_2, y_sombrero, w_1, b_1, w_2, b_2, y, X)
   lossEvo.append(loss)
   w_1, b_1, w_2, b_2 = desensoGradiente(w_2, b_2, w_1, b_1, alpha, gradiente)
   z_1, a_1, z_2, y_sombrero = fordward(w_1, w_2, b_1, b_2, X)
  return lossEvo, y_sombrero

lossEvo, y_sombrero = redNeuronal(X, y, w_1, b_1, w_2, b_2, alpha, epoch)
lossEvo = [round(i, 10) for i in lossEvo]
print(f"La evolución del error es: \n {lossEvo}")




