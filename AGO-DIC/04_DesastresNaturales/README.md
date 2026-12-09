# Reconocimiento de desastres naturales

Identifica en tiempo real si un escenario muestra un **incendio, inundación, desastre terrestre, infraestructura dañada o ningún desastre**. Usa MobileNetV2 con transfer learning y fine-tuning sobre un dataset público (licencia MIT).

```bash
pip install -r requirements.txt
python descargar_dataset.py
python entrenar.py
python detectar.py --pantalla     # también: cámara, --video, --imagen
```

Documentación completa: [DOCUMENTACION_DESASTRES_NATURALES.md](DOCUMENTACION_DESASTRES_NATURALES.md)
