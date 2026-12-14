# Inicio rápido
Usar Python 3.11 de 64 bits en una computadora (Windows, macOS o Linux con ruedas compatibles). No se exige GPU. Colab es alternativa para entrenamiento, no para el capturador local. No subir imágenes a servicios públicos.
1. Descomprimir el paquete. En la carpeta, ejecutar `python -m venv .venv` y activar el entorno (Windows PowerShell: `.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`).
2. `python -m pip install -r requirements.txt`.
3. Capturar: `python capturar_datos.py p01 s1 piedra --count 15`. Repetir para los tres gestos, las cuatro sesiones y los tres participantes. Espacio guarda una foto; variar pose entre fotos. También se aceptan fotos manuales o `--video archivo.mp4`. No dividir un video entre sesiones. Para pruebas de robustez usar sesiones `normal`, `poca_luz`, `inclinada`, `otra_mano`, `personal` con p03.
4. `python -m jupyter notebook` y abrir Proyecto_Estudiante.ipynb. Completar features.py antes de ejecutar los experimentos.
5. Después de guardar el modelo, completar app.py y ejecutar `python app.py` en la misma carpeta.
6. Si la instalación o cámara falla, usar imágenes manuales y documentar la incidencia; consultar al profesor. No utilizar un clasificador de gestos preentrenado.
