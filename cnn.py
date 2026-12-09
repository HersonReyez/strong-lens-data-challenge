import numpy as np
import matplotlib.pyplot as plt
from time import time
from astropy.io import fits

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from keras import models
from keras import layers
import tensorflow as tf

import os
import glob

import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

print("TensorFlow:", tf.__version__)
print("GPUs:", tf.config.list_physical_devices('GPU'))

# ==========================================
# Cargar y preparar datos
# ==========================================

# Cargar datos
def cargar_directorio(ruta, etiqueta):
    archivos = glob.glob(os.path.join(ruta, '*_g.fits'))
    X = []
    Y = []
    
    for archivo in archivos:
        with fits.open(archivo) as hdul:
            # Estructura de dataset
            datos = hdul[1].data[0][1]
            
            # forzar a float32 (Ahorra 50% de RAM)
            scaler = StandardScaler()
            esc_datos = scaler.fit_transform(datos)
            #X.append(esc_datos.astype('float32'))
            X.append(datos.astype('float32'))
            Y.append(etiqueta)
            
    return np.array(X), np.array(Y)

print("Cargando datos de entrenamiento y validación...")
# Cargar Lentes (Etiqueta 1)
x_len_hsc, y_len_hsc = cargar_directorio("hsc_lenses", 1)
x_len_slsim, y_len_slsim = cargar_directorio("slsim_lenses", 1)

# Cargar No-Lentes (Etiqueta 0)
x_non_hsc, y_non_hsc = cargar_directorio("hsc_nonlenses", 0)
x_non_slsim, y_non_slsim = cargar_directorio("slsim_nonlenses", 0)

print(f"Dimensiones de X_tot: {x_len_hsc.shape}")
print(f"Dimensiones de X_tot: {x_len_slsim.shape}")
print(f"Dimensiones de X_tot: {x_non_hsc.shape}")
print(f"Dimensiones de X_tot: {x_non_slsim.shape}")

# Juntar todo
x_tot = np.vstack((x_len_hsc, x_non_hsc, x_len_slsim, x_non_slsim))
del x_len_hsc, x_non_hsc, x_len_slsim, x_non_slsim

y_tot = np.concatenate((y_len_hsc, y_non_hsc, y_len_slsim, y_non_slsim))
del y_len_hsc, y_non_hsc, y_len_slsim, y_non_slsim

# reshape
x_tot = x_tot.reshape((-1, 41, 41, 1))
data_shape = x_tot.shape[1:]

print("\n===== VERIFICACIÓN DE DATOS =====")
# Verificación Analítica
print(f"Dimensiones de X_tot: {x_tot.shape}") 
print(f"Dimensiones de Y_tot: {y_tot.shape}") 
print('data shape:', data_shape)

clases, conteos = np.unique(y_tot, return_counts=True)
print(f"Distribución de clases: 0 (No lente) = {conteos[0]}, 1 (Lente) = {conteos[1]}")

# Dividir datos 80% entrenamiento y 20% prueba
print("Dividiendo datos...")
x_train_80, x_test_20, y_train_80, y_test_20 = train_test_split(
    x_tot, y_tot, test_size=0.2, random_state=1
)

# ==========================================
# RED NEURONAL CONVOLUCIONAL (CNN)
# ==========================================
convnet = models.Sequential()

convnet.add(layers.Conv2D(filters=8, kernel_size=(3, 3), activation='relu', input_shape=data_shape, name='conv1'))
convnet.add(layers.Dropout(0.25, name='dropout1'))
convnet.add(layers.MaxPooling2D(pool_size=(2, 2), name='pooling1'))

convnet.add(layers.Conv2D(filters=8, kernel_size=(3, 3), activation='relu', name='conv2'))
convnet.add(layers.Dropout(0.25, name='dropout2'))
convnet.add(layers.MaxPooling2D(pool_size=(2, 2), name='pooling2'))

convnet.add(layers.Flatten(data_format=None, name='flatten'))

convnet.add(layers.Dense(32, activation='relu', name='dense1'))
convnet.add(layers.Dropout(0.25, name='dropout3'))

convnet.add(layers.Dense(2, activation='softmax', name='output'))

# definir optimizador, función de pérdida y métricas
opt = tf.keras.optimizers.RMSprop(learning_rate=0.0075)
convnet.compile(optimizer=opt, loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print(convnet.summary())

# ==========================================
# ENTRENAMIENTO Y PRECISIÓN
# ==========================================

# entrenando la red
print("\nIniciando entrenamiento...")
tic = time()
history = convnet.fit(x_train_80, y_train_80, epochs=10, batch_size=128, validation_split=0.16666)
print('total training time:', time()-tic, 'seconds')

# Precisión
results = convnet.evaluate(x_test_20, y_test_20)
print('test loss:', results[0])
print('test accuracy:', results[1])

# Matriz de confusion
pred = convnet.predict(x_test_20)
predictions = np.argmax(pred, 1)
test_labs = y_test_20
matrix = confusion_matrix(test_labs, predictions)
print(matrix)

# --- REPORTE DE CLASIFICACIÓN ---
print("\n===== REPORTE DE CLASIFICACIÓN =====")
reporte = classification_report(test_labs, predictions, target_names=['No Lente', 'Lente'])
print(reporte)

# Ver historial de desempeño
history_dict = history.history
history_dict.keys()

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs = range(1, len(acc)+1)

# figure
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.plot(epochs, loss, 'b', label='Training loss')
plt.plot(epochs, val_loss, 'g', label='Validation loss')
plt.title('Training and validation loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.subplot(1,2,2)
plt.plot(epochs, acc, 'r', label='Training accuracy')
plt.plot(epochs, val_acc, 'g', label='Validation accuracy')
plt.title('Training and validation accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

'''
# ==========================================
# VISUALIZACIÓN DE MAPAS DE CARACTERÍSTICAS (Feature Maps)
# ==========================================
print("\nGenerando visualización de activaciones de la primera capa...")

# 1. Construimos una red que contenga SÓLO la primera capa 'conv1'
capa1 = models.Sequential()
capa1.add(convnet.get_layer('conv1'))

# 2. Seleccionamos un índice de imagen entre 0 y el tamaño de tu x_test_20
idx = 300

# Usamos slicing [idx:idx+1] para que la forma siga siendo (1, 41, 41, 1) y no (41, 41, 1)
imagen_prueba = x_test_20[idx:idx+1] 

# 3. Aplicar la capa a la imagen para obtener los Feature Maps
filtered_image = capa1.predict(imagen_prueba)

# --- PLOT DE LA IMAGEN ORIGINAL ---
plt.figure(figsize=(3, 3))
plt.rcParams.update({'font.size': 10})
# Extraemos la imagen de prueba para visualizarla (le quitamos las dimensiones extra)
plt.imshow(x_test_20[idx, :, :, 0], cmap='viridis', origin='lower')
plt.title(f'Imagen Original (Input {idx})')
plt.axis('off')
plt.show()

# --- PLOT DE LOS RESULTADOS DE LOS 8 FILTROS ---
plt.figure(figsize=(16, 8))
plt.rcParams.update({'font.size': 10})

# Iteramos de 0 a 8 porque tu capa conv1 tiene 8 filtros
for i in range(8):
    # Creamos un grid de 2 filas y 4 columnas (2x4 = 8)
    plt.subplot(2, 4, i+1)
    
    # filtered_image tiene forma (1, 39, 39, 8). Seleccionamos el filtro 'i'
    plt.imshow(filtered_image[0, :, :, i], cmap='viridis', origin='lower')
    plt.title('Mapa del Filtro ' + str(i+1))
    plt.axis('off')

# Mostrar todo
plt.tight_layout()
plt.show()
'''