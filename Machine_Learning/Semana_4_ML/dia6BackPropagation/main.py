from entrenamiento import funcionPerdida
from neurona import ReLu, neurona

# Datos de entrada de la Neurona: 
X = [1, 2, 3, 4, 5]
y = [3, 5, 7, 9, 11]

#Parametros  de la neurona: 
w_1 = 0.5
b_1 = 0.2

w_2 = 0.8
b_2 = 0.1

alpha = 0.01

#Aplicación del fordward pass: 

def fordward(w_1, w_2, b_1, b_2, X):
  aux = []
  y_sombrero = []
  for i in range(2):
    w = w_1 if i == 0 else w_2
    b = b_1 if i == 0 else b_2
    for j in range(len(X)):
     if i == 0: 
      aux.append(ReLu(neurona(X[j], w, b)))
     else: 
      y_sombrero.append(neurona(aux[j], w, b))
    
    

  return y_sombrero
MSE = funcionPerdida(y, fordward(w_1, w_2, b_1, b_2, X))
print(f"El MSE de los datos es {MSE}")
print(f"Comparamos los valores de y y y_sombrero: \n y = {y} \n y_sombrero = {fordward(w_1, w_2, b_1, b_2, X)} ")

