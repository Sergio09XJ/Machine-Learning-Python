
# Construcción de la neurona: 

def ReLu(valor);
 return valor if valor > 0 else 0

def neurona(x, w, b, funcion): 
    return funcion(((w * x) + b))

