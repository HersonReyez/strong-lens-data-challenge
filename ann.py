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
            
            # APLANAR la imagen de 41x41 a un vector de 1681
            # forzar a float32 (Ahorra 50% de RAM)
            X.append(datos.flatten().astype(np.float32))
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

print("\n===== VERIFICACIÓN DE DATOS =====")
# Verificación Analítica
print(f"Dimensiones de X_tot: {x_tot.shape}") 
print(f"Dimensiones de Y_tot: {y_tot.shape}") 

clases, conteos = np.unique(y_tot, return_counts=True)
print(f"Distribución de clases: 0 (No lente) = {conteos[0]}, 1 (Lente) = {conteos[1]}")

# Escalar datos X
scaler = StandardScaler()
x_enc = scaler.fit_transform(x_tot)

# Dividir datos 80% entrenamiento y 20% prueba
print("Dividiendo datos...")
x_train_80, x_test_20, y_train_80, y_test_20 = train_test_split(
    x_tot, y_tot, test_size=0.2, random_state=1
)

print(f"Dimensiones de x_train_80: {x_train_80.shape}")
print(f"Dimensiones de x_test_20: {x_test_20.shape}")

# ==========================================
# RED NEURONAL ARTIFICIAL (Multilayer Perceptron)
# ==========================================

# para inicializar un modelo NN secuencial nuevo
network = models.Sequential()

network.add(layers.Dense(64, activation='relu', input_dim=1681, name='hidden-layer1'))
network.add(layers.Dropout(0.25, name='dropout1'))

network.add(layers.Dense(2, activation='softmax', name='output'))

# definir optimizador, función de pérdida y métricas
opt = tf.keras.optimizers.RMSprop(learning_rate=0.0075)
network.compile(optimizer=opt, loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print(network.summary())

# ==========================================
# ENTRENAMIENTO Y PRECISIÓN
# ==========================================

# entrenando la red
print("\nIniciando entrenamiento...")
tic = time()
history = network.fit(x_train_80, y_train_80, epochs=10, validation_split=0.16666)
print('total training time:', time()-tic, 'seconds')

# Precisión
results = network.evaluate(x_test_20, y_test_20)
print('results loss:', results[0])
print('results accuracy:', results[1])

# Matriz de confusion
print("\n===== MATRIZ DE COFUSION =====")
pred = network.predict(x_test_20)
predictions = np.argmax(pred, 1)
test_labs = y_test_20
matrix = confusion_matrix(test_labs, predictions)
print("                Predicción: No Lente Predicción: Lente")
print("Real: No Lente", matrix[0])
print("Real: No Lente", matrix[1])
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