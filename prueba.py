import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import sys
import json
from tensorflow.keras.preprocessing import image

# === VERIFICACIÓN DE ARGUMENTO ===
if len(sys.argv) < 2:
    print("❌ Debes indicar la ruta a una imagen. Uso:")
    print("   py predecir.py ruta/a/la/imagen.jpg")
    sys.exit()

ruta_img = sys.argv[1]

# === CARGAR MODELO Y CLASES ===
print("🔄 Cargando modelo...")
modelo = tf.keras.models.load_model("modelo_reconocimiento.h5")
with open("clases_entrenadas.json") as f:
    class_names = json.load(f)

# === PREPROCESAR IMAGEN ===
print(f"🖼️ Cargando imagen: {ruta_img}")
img = image.load_img(ruta_img, target_size=(180, 180))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)  # No normalizar: ya lo hace el modelo

# === HACER PREDICCIÓN ===
predicciones = modelo.predict(img_array)[0]  # vector con probabilidades
indice_pred = np.argmax(predicciones)
clase_predicha = class_names[indice_pred]
confianza = predicciones[indice_pred] * 100

# === MOSTRAR RESULTADO ===
print("\n📊 Probabilidades:")
for i, prob in enumerate(predicciones):
    print(f"  {class_names[i]}: {prob*100:.2f}%")

print(f"\n✅ Predicción final: {clase_predicha} ({confianza:.2f}%)")

# === MOSTRAR IMAGEN ===
plt.imshow(img)
plt.title(f"{clase_predicha} ({confianza:.2f}%)")
plt.axis("off")
plt.show()