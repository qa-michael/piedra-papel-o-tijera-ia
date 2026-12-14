from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import mediapipe as mp

# Orden fijo de las clases y nombres de las 63 columnas de coordenadas.
CLASSES = ['piedra', 'papel', 'tijera']
COLS = [f'p{i}_{a}' for i in range(21) for a in 'xyz']

# Configurar MediaPipe para localizar una sola mano en una imagen estática.
def detector():
    return mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    )

# Extraer los puntos de referencia y devolver también una imagen anotada.
def extract(rgb, hand_detector):
    result = hand_detector.process(np.ascontiguousarray(rgb, dtype=np.uint8))
    if not result.multi_hand_landmarks:
        return (None, rgb.copy())
    hand = result.multi_hand_landmarks[0]
    h, w = rgb.shape[:2]
    # x y z en unidades relativas al ancho, para corregir relación de aspecto.
    points = np.array([[v.x, v.y * h / w, v.z] for v in hand.landmark], dtype=float)
    annotated = rgb.copy()
    mp.solutions.drawing_utils.draw_landmarks(
        annotated,
        hand,
        mp.solutions.hands.HAND_CONNECTIONS
    )
    return (points, annotated)

# Recorrer las fotografías y registrar las detecciones, incluso las fallidas.
def build_csv(folder='dataset', output='landmarks.csv'):
    rows = []
    with detector() as d:
        for f in sorted(Path(folder).glob('*/*/*/*')):
            if f.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
                continue
            person, session, label = f.parts[-4:-1]
            if label not in CLASSES:
                continue
            bgr = cv2.imread(str(f))
            points = None if bgr is None else extract(
                cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                d
            )[0]
            # Conservar los metadatos de cada fotografía y sus coordenadas.
            row = dict(
                path=str(f),
                person=person,
                session=session,
                label=label,
                detected=points is not None
            )
            row.update(dict(zip(
                COLS,
                points.ravel() if points is not None else np.full(63, np.nan)
            )))
            rows.append(row)
    if not rows:
        raise ValueError('No se encontraron imágenes en dataset/persona/sesion/gesto/')
    df = pd.DataFrame(rows)
    df.to_csv(output, index=False)
    return df

# Separar las sesiones sin mezclar al participante reservado para prueba.
def split_masks(df):
    train = df.person.isin(['p01', 'p02']) & df.session.isin(['s1', 's2', 's3'])
    val = df.person.isin(['p01', 'p02']) & df.session.eq('s4')
    test = df.person.eq('p03') & df.session.isin(['s1', 's2', 's3', 's4'])
    return (train, val, test)
