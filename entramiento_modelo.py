import tensorflow as tf
import matplotlib.pyplot as plt
import os
import json
import matplotlib.pyplot as plt

# === PARÁMETROS DE CONFIGURACIÓN ===

ruta_dataset = "datos"
img_height = 180
img_width = 180
batch_size = 32
validation_split = 0.2
seed = 123
epochs = 30

# === CARGA DE IMÁGENES ===

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    ruta_dataset,
    validation_split=validation_split,
    subset="training",
    seed=seed,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    ruta_dataset,
    validation_split=validation_split,
    subset="validation",
    seed=seed,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

class_names = train_ds.class_names
with open("clases_entrenadas.json", "w") as f:
    json.dump(class_names, f)

print("Clases detectadas:", class_names)

# === OPTIMIZACIÓN DEL PIPELINE ===

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# === AUMENTO DE DATOS ===

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])

# === BASE PREENTRENADA: MobileNetV2 ===

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(img_height, img_width, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = True  # congelamos pesos

# === MODELO COMPLETO ===

inputs = tf.keras.Input(shape=(img_height, img_width, 3))
x = data_augmentation(inputs)
x = tf.keras.layers.Rescaling(1./255)(x)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(128, activation='relu')(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(len(class_names), activation='softmax')(x)

model = tf.keras.Model(inputs, outputs)

# Guardar class_names como atributo del modelo
model.class_names = class_names  # esto se mantendrá en el archivo .h5

# === COMPILACIÓN ===

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# === CALLBACKS ===

early_stopping = tf.keras.callbacks.EarlyStopping(
    patience=3,
    restore_best_weights=True
)

# === ENTRENAMIENTO ===



history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
    callbacks=[early_stopping]
)

# === GUARDAR EL MODELO (con metadata) ===

model.save("modelo_reconocimiento.h5", include_optimizer=True, save_format="h5")
print("✅ Modelo guardado con class_names dentro de modelo_reconocmiento.h5")

# === GRAFICAR RESULTADOS ===

plt.figure(figsize=(12, 5))

# Precisión
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Validación')
plt.xlabel('Épocas')
plt.ylabel('Precisión')
plt.title('Precisión del modelo')
plt.legend()
plt.grid(True)

# Pérdida
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Entrenamiento')
plt.plot(history.history['val_loss'], label='Validación')
plt.xlabel('Épocas')
plt.ylabel('Pérdida')
plt.title('Pérdida del modelo')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()