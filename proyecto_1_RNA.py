'''
Script en Python.
Este script es un tutorial que esta creado desde hace más o menos un año,
con lo cual los módulos que usemos para hacerlo estarán actualizados.

Introducción a Keras: Implementando una RNA para clasificación de 
imágenes.
    Debemos tener en cuanta los siguientes puntos:

    1- Prepara tu conjunto de datos de entrenamiento: vectores de
        entrada y de salida.
    2- Define la arquitectura de la Red Neuronal Artificial.
    3- Configura el proceso de aprendizaje mediante la selección de 
        una función de error, una función de optimización y diferentes
        métricas para monitorizar el proceso.
    4- Entrena la RNA con tu conjunto de datos de entrenaiento mediante
        el uso del método fit().
    5- Realiza predicciones (inferencia) para nuevos ejemplos que no 
        estaban en los conjuntos de datos de entrenamiento.
'''
'''
0. Importar librerías externas.

Lo primero que debe hacerse es importar las libfrerías específicas 
    necesarias para la implementación de la Red Neuronal Artificial. En
    este caso, el framework que vamos a utilizar es Keras.
La última versión de Keras puede instalarse mediante el paquete 
    keras-core.
Con la nueva versión de Keras podemos seleccionar el backend que queremos
    utilizar. Por defecto se selecciona tensorflow, sin embargo, tenemos
    disponibles otros backends como pytorch o jax.
El backend debe configurarse antes de importar Keras y no puede cambiarse
    después de la importación. Para ello:

    import os
    os.environ['KERAS_BACKEND']='torch'

    Importamos Keras con el backend seleccionado:
    import keras_core
'''

# Cambiamos el backend a torch
import os
os.environ['KERAS_BACKEND'] = 'tensorflow'

import keras_core
from tensorflow import keras
import tensorflow as tf
tf.test.gpu_device_name()
