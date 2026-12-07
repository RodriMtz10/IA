# Esquivar IA – Red Neuronal

Juego del cascarón del profesor (moverse en 8 direcciones esquivando 2 pelotas que rebotan y un ovni que persigue), con una **red neuronal multicapa** que aprende a jugar a partir de tus partidas.

- Trayectorias de las pelotas predichas con rebotes, en color según el peligro.
- Brújula en pantalla con la probabilidad que la red da a cada dirección.
- Búsqueda automática de arquitectura y regularización, con early stopping y entrenamiento en segundo plano.

## Ejecutar

```bash
pip install -r requirements.txt
python juego_pygame_esquivar_centro.py
```

Menú: **M** jugar y generar datos → **T** entrenar → **A** ver jugar a la IA → **G** gráficas.

Documentación completa: [DOCUMENTACION_RED_NEURONAL.md](DOCUMENTACION_RED_NEURONAL.md)
