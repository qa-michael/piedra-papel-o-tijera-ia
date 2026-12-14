import numpy as np

# Preparar los 21 puntos de la mano según el modo de normalización elegido.
def normalize_landmarks(points, mode='scale'):
    """(21,3) -> (63,); modos raw, position, scale."""
    if mode not in ('raw', 'position', 'scale'):
        raise ValueError(f'Modo de normalización inválido: {mode!r}')

    points = np.asarray(points, dtype=float)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError('Se requieren 21 puntos con 3 coordenadas finitas.')
    if mode == 'raw':
        return points.ravel()

    centered = points - points[0]
    if mode == 'scale':
        max_squared_distance = np.einsum('ij,ij->i', centered, centered).max()
        if max_squared_distance == 0:
            raise ValueError('La distancia máxima a la muñeca es cero.')
        centered /= np.sqrt(max_squared_distance)
    return centered.ravel()
