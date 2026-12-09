"""Paso 2: entrena el clasificador de caras con los embeddings de tu dataset.

Uso:
    python preparar_dataset.py     (antes)
    python entrenar.py

Genera modelo_caras.joblib y, en resultados/:
- reporte.txt y matriz_confusion.png   (validación cruzada con dataset/)
- prueba_real/                          (si existe dataset_prueba/)
- embeddings_2d.png                     (cada cara como un punto: se ven los grupos)
- similitudes.png                       (por qué funciona el umbral de similitud)
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from modelo import DESCONOCIDO, ReconocedorCaras
from preparar_dataset import MINIMO_POR_PERSONA
from rostros import (
    CARPETA_RESULTADOS,
    CLASE_OTROS,
    RUTA_EMBEDDINGS,
    RUTA_EMBEDDINGS_PRUEBA,
    RUTA_MODELO,
    UMBRAL_SIMILITUD,
)


def crear_clasificador():
    # Regresión logística: suficiente porque SFace ya separa bien a las personas.
    # class_weight="balanced": "Otros" tiene más fotos que cada persona.
    return LogisticRegression(C=10.0, class_weight="balanced", max_iter=5000)


def guardar_matriz(reales, predichas, etiquetas, titulo, carpeta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    carpeta.mkdir(parents=True, exist_ok=True)
    matriz = confusion_matrix(reales, predichas, labels=etiquetas)
    lado = max(5, 0.8 * len(etiquetas) + 3)
    fig, ax = plt.subplots(figsize=(lado, lado * 0.85))
    ConfusionMatrixDisplay(matriz, display_labels=etiquetas).plot(ax=ax, cmap="Blues", colorbar=False,
                                                                  xticks_rotation=45)
    ax.set_title(titulo)
    fig.savefig(carpeta / "matriz_confusion.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def graficar_embeddings(X, y, carpeta):
    """PCA a 2D: cada punto es una cara. Fotos de la misma persona quedan juntas."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    puntos = PCA(n_components=2, random_state=0).fit_transform(X)
    fig, ax = plt.subplots(figsize=(8, 6))
    for clase in sorted(set(y), key=lambda c: (c == CLASE_OTROS, c)):
        m = y == clase
        estilo = dict(s=12, alpha=0.35, c="gray") if clase == CLASE_OTROS else dict(s=22, alpha=0.8)
        ax.scatter(puntos[m, 0], puntos[m, 1], label=f"{clase} ({m.sum()})", **estilo)
    ax.set_title("Embeddings de SFace proyectados a 2D (PCA)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(carpeta / "embeddings_2d.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def graficar_similitudes(X, y, carpeta):
    """Similitud coseno entre fotos de la misma persona vs. contra otras personas."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    misma, distinta = [], []
    for clase in set(y) - {CLASE_OTROS}:
        A = X[y == clase]
        B = X[y != clase]
        S = A @ A.T
        misma.extend(S[np.triu_indices(len(A), k=1)])
        distinta.extend((A @ B.T).ravel())
    if not misma:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(distinta, bins=60, alpha=0.6, density=True, label="personas distintas")
    ax.hist(misma, bins=60, alpha=0.6, density=True, label="misma persona")
    ax.axvline(UMBRAL_SIMILITUD, color="black", linestyle="--", label=f"umbral {UMBRAL_SIMILITUD}")
    ax.set_xlabel("Similitud coseno entre dos caras")
    ax.set_title("Dos fotos de la misma persona se parecen mucho más que dos personas distintas")
    ax.legend()
    fig.savefig(carpeta / "similitudes.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    if not RUTA_EMBEDDINGS.exists():
        raise SystemExit("Primero ejecuta: python preparar_dataset.py")

    datos = np.load(RUTA_EMBEDDINGS)
    X, y = datos["X"], datos["y"]
    clases, conteo = np.unique(y, return_counts=True)
    validas = [c for c, n in zip(clases, conteo) if n >= MINIMO_POR_PERSONA]
    m = np.isin(y, validas)
    X, y = X[m], y[m]
    print("Caras por clase:", {c: int(n) for c, n in zip(*np.unique(y, return_counts=True))})
    if len(validas) < 2:
        raise SystemExit("Se necesitan al menos 2 clases.")

    CARPETA_RESULTADOS.mkdir(exist_ok=True)

    # ---- Validación cruzada (5 particiones) ----
    k = int(min(5, np.min(np.unique(y, return_counts=True)[1])))
    pred = cross_val_predict(crear_clasificador(), X, y, cv=StratifiedKFold(k, shuffle=True, random_state=42))
    reporte = classification_report(y, pred, zero_division=0)
    exactitud = float(np.mean(pred == y))
    (CARPETA_RESULTADOS / "reporte.txt").write_text(
        f"Validación cruzada ({k} particiones) con dataset/\nExactitud: {exactitud:.3f}\n\n{reporte}",
        encoding="utf-8",
    )
    guardar_matriz(y, pred, sorted(set(y)), f"Validación cruzada (exactitud {exactitud:.1%})", CARPETA_RESULTADOS)
    print(f"\nValidación cruzada ({k} particiones): exactitud {exactitud:.3f}\n{reporte}")
    print("Ojo: si las fotos de una persona son de una sola sesión, esta validación sale optimista.\n"
          "La medición honesta es dataset_prueba/ (fotos de otro día).")

    # ---- Modelo final con todos los datos ----
    clasificador = crear_clasificador().fit(X, y)
    referencias = {str(c): X[y == c] for c in clasificador.classes_}
    reconocedor = ReconocedorCaras(clasificador, referencias)
    reconocedor.guardar()

    graficar_embeddings(X, y, CARPETA_RESULTADOS)
    graficar_similitudes(X, y, CARPETA_RESULTADOS)

    # ---- Prueba real ----
    if RUTA_EMBEDDINGS_PRUEBA.exists():
        prueba = np.load(RUTA_EMBEDDINGS_PRUEBA)
        if len(prueba["y"]):
            resultados = reconocedor.identificar(prueba["X"])
            # Lo correcto: su nombre si el modelo la conoce; si no (u "Otros"), "Desconocido"
            esperados = [c if (c in referencias and c != CLASE_OTROS) else DESCONOCIDO for c in prueba["y"]]
            obtenidos = [r.nombre for r in resultados]
            exactitud_real = float(np.mean([a == b for a, b in zip(esperados, obtenidos)]))
            etiquetas = sorted(set(esperados) | set(obtenidos))
            carpeta = CARPETA_RESULTADOS / "prueba_real"
            guardar_matriz(esperados, obtenidos, etiquetas, f"Prueba real (exactitud {exactitud_real:.1%})", carpeta)
            lineas = [f"{'foto':<40} {'esperado':<14} {'obtenido':<14} {'prob':>5} {'simil':>6}"]
            for ruta, esp, r in zip(prueba["rutas"], esperados, resultados):
                marca = "" if esp == r.nombre else "   <- error"
                lineas.append(f"{str(ruta)[:40]:<40} {esp:<14} {r.nombre:<14} {r.probabilidad:>5.2f} {r.similitud:>6.2f}{marca}")
            texto = f"Exactitud: {exactitud_real:.3f}\n\n" + "\n".join(lineas)
            (carpeta / "reporte.txt").write_text(texto, encoding="utf-8")
            print(f"\nPRUEBA REAL (dataset_prueba/, fotos nunca vistas): exactitud {exactitud_real:.3f}")
            print("\n".join(lineas))

    print(f"\nModelo guardado en {RUTA_MODELO.name}. Gráficas en resultados/.")
    print("Ahora: python reconocer.py")


if __name__ == "__main__":
    main()
