from pathlib import Path

CARPETA = Path(__file__).resolve().parent
CARPETA_DESCARGA = CARPETA / "dataset_descarga"   # copia tal cual del repositorio
CARPETA_DATASET = CARPETA / "dataset"             # dataset/{train,val,test}/<clase>/
CARPETA_RESULTADOS = CARPETA / "resultados"
RUTA_MODELO = CARPETA / "modelo_desastres.keras"
RUTA_INFO = CARPETA / "modelo_desastres.json"

# Dataset público (licencia MIT) en Hugging Face, con carpetas train/val/test
REPO_DATASET = "Luwayy/disaster-images-dataset"

# Carpeta original -> clase que usamos.
# Human_Damage (personas heridas) se deja fuera: no es un tipo de desastre.
CLASES_ORIGINALES = {
    "Fire_Disaster": "incendio",
    "Water_Disaster": "inundacion",
    "Land_Disaster": "desastre_terrestre",
    "Damaged_Infrastructure": "infraestructura_danada",
    "Non_Damage": "sin_desastre",
}

# Nombre que se muestra en pantalla
NOMBRES = {
    "incendio": "Incendio",
    "inundacion": "Inundación",
    "desastre_terrestre": "Desastre terrestre",
    "infraestructura_danada": "Infraestructura dañada",
    "sin_desastre": "Sin desastre",
}

CLASES = list(CLASES_ORIGINALES.values())

TAM = 224                 # entrada de MobileNetV2
LADO_MAXIMO_GUARDADO = 320  # las fotos se guardan reducidas: entrenar es más rápido
