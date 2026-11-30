
# Creación de la función de Perdida Loss

def funcionPerdida(y, y_sombrero):
    if len(y) != len(y_sombrero):
        raise ValueError("La longitud de las predicciones no coincide la de los targets.")

        suma = 0
        for i in range(len(y)):
          suma += ((y[i] - y_sombrero[i]) ** 2)
        return suma / len(y)


# Creación de Backward Pass
def derivadasMultivariables(y, y_sombrero):

    return ((-2 * (y - y_sombrero)) / n )


# Gradiente Descent 


#3 implementamos el Descenso de gradiente

def DescensoGradiente(theta, alpha, epochs): 
   if len(theta) != 3: 
        raise ValueError("tus parametros deben tener una cantidad de 3. ")

   evoCostos = [costo_MSE(theta)]
   thetaAux = [theta[0], theta[1], theta[2]]
   evoThetaUno  = [theta[0]]
   evoThetaDos  = [theta[1]]
   evoThetaTres = [theta[2]]
   for i in range(epochs):
        theta[0] = theta[0] - ( alpha * derivadasMultivariables(thetaAux)[0])
        theta[1] = theta[1] - ( alpha * derivadasMultivariables(thetaAux)[1])
        theta[2] = theta[2] - ( alpha * derivadasMultivariables(thetaAux)[2])
        thetaAux = [theta[0], theta[1], theta[2]]
        evoCostos.append(costo_MSE(theta))
        evoThetaUno.append(theta[0])
        evoThetaDos.append(theta[1])
        evoThetaTres.append(theta[2])
    
   return evoCostos, evoThetaUno, evoThetaDos, evoThetaTres
