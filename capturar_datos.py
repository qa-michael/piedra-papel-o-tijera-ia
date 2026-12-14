"""Ejecutar localmente. Espacio captura; q termina. No captura rostros."""
import argparse, time
from pathlib import Path
import cv2

# Configuración de la captura: identificador anónimo, sesión, gesto y fuente.
p = argparse.ArgumentParser()
p.add_argument('person')
p.add_argument('session')
p.add_argument('gesture', choices=['piedra', 'papel', 'tijera'])
p.add_argument('--count', type=int, default=15)
p.add_argument('--video')
p.add_argument('--camera', type=int, default=0)

# Crear la carpeta de destino según la estructura de datos del proyecto.
a = p.parse_args()
folder = Path('dataset') / a.person / a.session / a.gesture
folder.mkdir(parents=True, exist_ok=True)

# Abrir la cámara local o el archivo de video indicado.
cap = cv2.VideoCapture(a.video if a.video else a.camera)
if not cap.isOpened():
    raise SystemExit('No se pudo abrir la cámara o video')

# Contar imágenes y seleccionar aproximadamente dos fotogramas por segundo en video.
n = 0
frame_i = 0
stride = max(1, int(cap.get(cv2.CAP_PROP_FPS) or 30) // 2)
try:
    while n < a.count:
        ok, frame = cap.read()
        if not ok:
            break
        frame_i += 1
        # En video, tomar muestras a intervalos; en cámara, usar la barra espaciadora.
        if a.video:
            save = frame_i % stride == 0
        else:
            preview = frame.copy()
            cv2.putText(
                preview,
                f'{a.gesture}: {n}/{a.count} | SPACE / q',
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            cv2.imshow('Captura', preview)
            key = cv2.waitKey(1) & 255
            if key == ord('q'):
                break
            save = key == 32
        # Guardar la imagen con un nombre único y comprobar que se escribió.
        if save:
            if not cv2.imwrite(str(folder / f'{time.time_ns()}.jpg'), frame):
                raise IOError('No se pudo guardar')
            n += 1

# Liberar la cámara y cerrar las ventanas, incluso si ocurre un error.
finally:
    cap.release()
    cv2.destroyAllWindows()
print(f'Guardadas {n} imágenes en {folder}')
