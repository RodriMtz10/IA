import warnings
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import entrenamiento as ent
from caracteristicas import NOMBRES_CARACTERISTICAS
from entrenamiento import NOMBRES_ACCIONES

CARPETA = Path(__file__).resolve().parent
ARCHIVO_MODELO = CARPETA / "modelo_red.joblib"
CARPETA_GRAFICAS = CARPETA / "graficas"


class ModeloIA:
    """IA basada en una Red Neuronal multicapa (MLPClassifier).

    entrada (34 características normalizadas)
      -> capas ocultas ReLU
      -> 9 salidas softmax (una por dirección)

    La arquitectura y la regularización (alpha) se eligen con validación
    cruzada. Se usa early stopping: la red deja de entrenar cuando deja de
    mejorar en un 10 % de datos que aparta para validar.
    """

    NOMBRE = "Red Neuronal (MLP)"

    REJILLA = {
        "red__hidden_layer_sizes": [(64, 32), (128, 64)],
        "red__alpha": [1e-3, 1e-2],
    }

    def __init__(self):
        self.reiniciar()

    def reiniciar(self):
        self.modelo: Optional[Pipeline] = None
        self.entrenado = False
        self.metricas = {}
        self.mejores_parametros = {}
        self._x_test = None
        self._y_test = None

    @property
    def red(self) -> MLPClassifier:
        return self.modelo.named_steps["red"]

    def _crear_modelo(self):
        return Pipeline([
            ("escalar", StandardScaler()),
            ("red", MLPClassifier(
                activation="relu",
                solver="adam",
                learning_rate_init=0.002,
                max_iter=300,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=12,
                random_state=42,
            )),
        ])

    # ------------------------------
    # ENTRENAMIENTO
    # ------------------------------

    def entrenar(self, registros) -> Tuple[bool, str]:
        ok, aviso, x, y, grupos, pesos, retraso = ent.preparar_datos(registros)
        if not ok:
            return False, aviso

        idx_train, idx_test = ent.dividir_por_bloques(x, y, grupos)
        x_train, y_train, g_train, w_train = x[idx_train], y[idx_train], grupos[idx_train], pesos[idx_train]
        x_test, y_test = x[idx_test], y[idx_test]

        busqueda = GridSearchCV(
            self._crear_modelo(),
            self.REJILLA,
            scoring=ent.puntaje_seleccion,
            cv=ent.validacion_cruzada(g_train),
            n_jobs=1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            # sample_weight: los frames de peligro pesan más que los de paseo
            busqueda.fit(x_train, y_train, groups=g_train, red__sample_weight=w_train)

        modelo = busqueda.best_estimator_
        y_pred = modelo.predict(x_test)

        self.modelo = modelo
        self.metricas = ent.calcular_metricas(y_test, y_pred, x_test)
        self.mejores_parametros = {k.replace("red__", ""): v for k, v in busqueda.best_params_.items()}
        self.mejores_parametros["retraso_frames"] = retraso
        self._x_test, self._y_test = x_test, y_test
        self.entrenado = True

        print("\n========== RED NEURONAL (MLP) ==========")
        print(f"Registros: {len(y)}  Combinaciones probadas: {len(busqueda.cv_results_['params'])}")
        print(f"Mejores parámetros: {self.mejores_parametros}")
        print(f"Arquitectura: {self.descripcion_arquitectura()}  Épocas: {self.red.n_iter_}")
        print(aviso)
        print(f"Dirección cercana ponderada por peligro (validación cruzada): {busqueda.best_score_:.3f}")
        print("En bloques de prueba (nunca vistos al entrenar):")
        for k, v in self.metricas.items():
            print(f"  {k:<22} {v:.3f}")
        print(ent.texto_reporte(y_test, y_pred, self.red.classes_))
        self.guardar()

        return True, (
            f"Red entrenada. Acierto en peligro: {self.metricas.get('dir_cercana_en_peligro', 0):.0%} | "
            f"Reacción: {retraso / 45 * 1000:.0f} ms | "
            f"Capas: {self.descripcion_arquitectura()}"
        )

    def descripcion_arquitectura(self):
        if not self.entrenado:
            return "?"
        capas = [self.red.n_features_in_, *self.red.hidden_layer_sizes, len(self.red.classes_)]
        return " -> ".join(str(c) for c in capas)

    # ------------------------------
    # GUARDAR / CARGAR
    # ------------------------------

    def guardar(self):
        ent.guardar(ARCHIVO_MODELO, {
            "caracteristicas": NOMBRES_CARACTERISTICAS,
            "modelo": self.modelo,
            "metricas": self.metricas,
            "mejores_parametros": self.mejores_parametros,
            "x_test": self._x_test,
            "y_test": self._y_test,
        })

    def cargar(self) -> Tuple[bool, str]:
        contenido, msg = ent.cargar(ARCHIVO_MODELO, NOMBRES_CARACTERISTICAS)
        if contenido is None:
            return False, msg
        self.modelo = contenido["modelo"]
        self.metricas = contenido["metricas"]
        self.mejores_parametros = contenido["mejores_parametros"]
        self._x_test = contenido["x_test"]
        self._y_test = contenido["y_test"]
        self.entrenado = True
        return True, msg

    # ------------------------------
    # PREDICCIÓN
    # ------------------------------

    def probabilidades(self, vector):
        resultado = {a: 0.0 for a in NOMBRES_ACCIONES}
        if not self.entrenado:
            return resultado
        for clase, p in zip(self.red.classes_, self.modelo.predict_proba([vector])[0]):
            resultado[int(clase)] = float(p)
        return resultado

    # ------------------------------
    # INFORMACIÓN / GRÁFICAS
    # ------------------------------

    def info_panel(self, vector):
        if not self.entrenado:
            return ["Sin entrenar (T en el menú)"]
        retraso = self.mejores_parametros.get("retraso_frames", 0)
        return [
            f"Capas: {self.descripcion_arquitectura()}",
            f"alpha: {self.mejores_parametros.get('alpha')}  Épocas: {self.red.n_iter_}  Reacción: {retraso / 45 * 1000:.0f} ms",
            f"Acierto en peligro: {self.metricas.get('dir_cercana_en_peligro', 0):.0%}  "
            f"general: {self.metricas['direccion_cercana']:.0%}",
        ]

    def generar_graficas(self) -> Tuple[bool, str]:
        if not self.entrenado:
            return False, "Primero entrena la red (T)."

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.inspection import permutation_importance
        from sklearn.metrics import ConfusionMatrixDisplay

        CARPETA_GRAFICAS.mkdir(exist_ok=True)
        clases = self.red.classes_
        nombres = [NOMBRES_ACCIONES[c] for c in clases]

        # 1) Curva de pérdida y puntaje de validación (early stopping)
        fig, ax1 = plt.subplots(figsize=(8, 4.5))
        ax1.plot(self.red.loss_curve_, color="#7b2cbf", label="Pérdida (entrenamiento)")
        ax1.set_xlabel("Época")
        ax1.set_ylabel("Pérdida (log-loss)")
        if getattr(self.red, "validation_scores_", None):
            ax2 = ax1.twinx()
            ax2.plot(self.red.validation_scores_, color="#e76f51", label="Exactitud (validación)")
            ax2.set_ylabel("Exactitud validación")
            ax2.legend(loc="center right")
        ax1.legend(loc="upper right")
        ax1.set_title(f"Aprendizaje de la red ({self.descripcion_arquitectura()})")
        ax1.grid(alpha=0.3)
        fig.savefig(CARPETA_GRAFICAS / "curva_aprendizaje.png", dpi=110, bbox_inches="tight")
        plt.close(fig)

        # 2) Matriz de confusión
        y_pred = self.modelo.predict(self._x_test)
        matriz = confusion_matrix(self._y_test, y_pred, labels=clases)
        fig, ax = plt.subplots(figsize=(8, 7))
        ConfusionMatrixDisplay(matriz, display_labels=nombres).plot(ax=ax, cmap="Purples", colorbar=False,
                                                                     xticks_rotation=45)
        ax.set_title("Matriz de confusión (bloques de prueba)")
        fig.savefig(CARPETA_GRAFICAS / "matriz_confusion.png", dpi=110, bbox_inches="tight")
        plt.close(fig)

        # 3) Importancia por permutación: cuánto empeora la red si se
        #    "revuelve" cada característica
        muestra = min(len(self._y_test), 2000)
        r = permutation_importance(self.modelo, self._x_test[:muestra], self._y_test[:muestra],
                                   n_repeats=5, random_state=42, scoring="accuracy")
        orden = np.argsort(r.importances_mean)[::-1][:12]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh([NOMBRES_CARACTERISTICAS[i] for i in orden][::-1], r.importances_mean[orden][::-1],
                xerr=r.importances_std[orden][::-1], color="#7b2cbf")
        ax.set_xlabel("Caída de exactitud al revolver la característica")
        ax.set_title("¿Qué datos usa más la red? (top 12)")
        fig.savefig(CARPETA_GRAFICAS / "importancia_caracteristicas.png", dpi=110, bbox_inches="tight")
        plt.close(fig)

        return True, "Gráficas guardadas en la carpeta graficas/."
