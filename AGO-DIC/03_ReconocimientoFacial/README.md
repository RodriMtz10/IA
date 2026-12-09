# Reconocimiento facial

Reconoce a personas por su cara en tiempo real. **YuNet** detecta las caras, **SFace** convierte cada una en un *embedding* de 128 números, y un clasificador **entrenado con tu dataset** decide de quién es. Si no se parece a nadie, muestra "Desconocido".

```bash
pip install -r requirements.txt
python capturar_rostros.py --nombre Ana   # o copia tus fotos a dataset/<persona>/
python descargar_lfw.py --otros 400       # clase "Otros"
python preparar_dataset.py
python entrenar.py
python reconocer.py                       # cámara; también --imagen y --video
```

Documentación completa: [DOCUMENTACION_RECONOCIMIENTO_FACIAL.md](DOCUMENTACION_RECONOCIMIENTO_FACIAL.md)
