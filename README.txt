Reconocimiento de imágenes con TensorFlow y redes neuronales
#INSTALACIÓN#
1. Instalar python (yo tengo la 3.10.9)

2. instalar tensorflow desde linea desde cmd:
python -m pip install --upgrade pip
python -m pip install tensorflow

#PREPARACIÓN#
Cargar del dataset:
Dentro del directorio, encontraremos la capreta "datos". En el ejemplo, se encuentran dos carpetas "perros" y "gatos". El script detecta automaticamente las carpetas y toma de su
nombre la categoria, lo que lo hace muy facilmente configurable.

Una vez ejecutado el ejemplo, recomiendo borrar esas carpetas, y crear nuevas categorias de pruebas. Las imagenes correspondiente a cada categoría deben ir dentro de la carpeta correspondiente a su categoria. Es importante que todas las categorías tengan aproximadamente el mismo numero de imagenes.
Apartir de unas 20 imágenes por categoría funciona con muy buena precisión.
#EJECUCIÓN#

ejecutar en el cmd, dentro del directorio donde tenemos el repositorio : "py clasificacion_mascotas.py"

Esto cargará el dataset, creara el modelo y lo entrenará, guardandolo en un archivo .h5 dentro del directorio.

#PRUEBAS#

Ejecutar en el cmd "py prueba.py imagen.jpg"

Sustituir imagen.jpg por alguna imagen no utilizada en el dataset para probar el resultado.

Suerte!