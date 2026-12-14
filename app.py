import numpy as np
import gradio as gr
import joblib
from utils import detector, extract, CLASSES
from features import normalize_landmarks

# Recuperar la configuración y cargar el modelo entrenado correspondiente.
meta = joblib.load('modelo_info.joblib')
if meta['kind'] == 'keras':
    from tensorflow.keras.models import load_model
    model = load_model('modelo_final.keras')
else:
    model = joblib.load('modelo_final.joblib')

# Convertir los puntos de referencia en probabilidades de los tres gestos.
def probabilities(points):
    sample = normalize_landmarks(points, mode=meta['mode']).reshape(1, -1)
    if meta['kind'] == 'keras':
        return model(sample, training=False).numpy()[0]
    return model.predict_proba(sample)[0, np.argsort(model.classes_)]

# Determinar el resultado de una ronda a partir de las dos clases.
def winner(user, computer):
    if user == computer:
        return 1
    return 0 if (user - computer) % 3 == 1 else 2

# Procesar una imagen, clasificar el gesto y actualizar el marcador.
def play(image, score):
    score = list(score)
    if image is None:
        return (None, {}, 'Capture una imagen', str(score), score)
    with detector() as d:
        points, annotated = extract(image, d)
    if points is None:
        return (annotated, {}, 'No se detectó una mano', str(score), score)
    probs = probabilities(points)
    labels = dict(zip(CLASSES, map(float, probs)))
    user = int(np.argmax(probs))
    if probs[user] < 0.7:
        return (annotated, labels, 'Repita el gesto', str(score), score)
    # Elegir al azar la jugada de la computadora y registrar el resultado.
    computer = int(np.random.default_rng().integers(3))
    r = winner(user, computer)
    score[r] += 1
    msg = f'Jugador: {CLASSES[user]} | Computadora: {CLASSES[computer]} | ' + [
        'Ganaste',
        'Empate',
        'Gana computadora'
    ][r]
    return (annotated, labels, msg, str(score), score)

def reset_score():
    return ('[0, 0, 0]', [0, 0, 0])


# Construir la interfaz gráfica y conectar sus controles con las funciones.
with gr.Blocks() as demo:
    gr.Markdown('# Piedra, papel o tijera IA')
    state = gr.State([0, 0, 0])
    image = gr.Image(sources=['webcam', 'upload'], type='numpy', label='Tu gesto')
    btn = gr.Button('Jugar')
    annotated = gr.Image(label='Puntos detectados')
    probs = gr.Label(num_top_classes=3)
    msg = gr.Textbox(label='Resultado')
    score = gr.Textbox(
        value='[0, 0, 0]',
        label='Marcador: jugador, empates, computadora'
    )
    btn.click(play, [image, state], [annotated, probs, msg, score, state])
    gr.Button('Reiniciar').click(reset_score, None, [score, state])

# Ejecutar la interfaz únicamente al iniciar este archivo como programa.
if __name__ == '__main__':
    demo.launch()
