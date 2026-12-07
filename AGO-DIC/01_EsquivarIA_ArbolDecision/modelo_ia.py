from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier, export_text

import entrenamiento as ent
from caracteristicas import NOMBRES_CARACTERISTICAS
from entrenamiento import NOMBRES_ACCIONES

CARPETA = Path(__file__).resolve().parent
ARCHIVO_MODELO = CARPETA / "modelo_arbol.joblib"
CARPETA_GRAFICAS = CARPETA / "graficas"


class ModeloIA:
    """IA basada en un Árbol de Decisión (DecisionTreeClassifier).

    Aprende reglas como:
        si p1_dmin <= 40 y p1_dy_min > 0 -> arriba
    ("si la pelota más peligrosa va a pasar a menos de 40 px y por debajo
    de mí, me muevo hacia arriba").

    Los hiperparámetros se eligen con validación cruzada (GridSearchCV).
    """

    NOMBRE = "Árbol de Decisión"

    # (el balanceo ya lo hacen los pesos por peligro, por eso no hay class_weight)
    REJILLA = {
        "criterion": ["gini", "entropy"],
        "max_depth": [6, 10, 14, 18],
        "min_samples_leaf": [10, 40, 80],
    }

    def __init__(self):
        self.reiniciar()

    def reiniciar(self):
        self.modelo: Optional[DecisionTreeClassifier] = None
        self.entrenado = False
        self.metricas = {}
        self.mejores_parametros = {}
        self._x_test = None
        self._y_test = None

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
            DecisionTreeClassifier(random_state=42),
            self.REJILLA,
            scoring=ent.puntaje_seleccion,
            cv=ent.validacion_cruzada(g_train),
            n_jobs=1,
        )
        # sample_weight: los frames de peligro pesan más que los de paseo
        busqueda.fit(x_train, y_train, groups=g_train, sample_weight=w_train)

        modelo = busqueda.best_estimator_
        y_pred = modelo.predict(x_test)

        self.modelo = modelo
        self.metricas = ent.calcular_metricas(y_test, y_pred, x_test)
        self.mejores_parametros = dict(busqueda.best_params_, retraso_frames=retraso)
        self._x_test, self._y_test = x_test, y_test
        self.entrenado = True

        print("\n========== ÁRBOL DE DECISIÓN ==========")
        print(f"Registros: {len(y)}  Combinaciones probadas: {len(busqueda.cv_results_['params'])}")
        print(f"Mejores parámetros: {self.mejores_parametros}")
        print(aviso)
        print(f"Dirección cercana ponderada por peligro (validación cruzada): {busqueda.best_score_:.3f}")
        print("En bloques de prueba (nunca vistos al entrenar):")
        for k, v in self.metricas.items():
            print(f"  {k:<22} {v:.3f}")
        print(ent.texto_reporte(y_test, y_pred, modelo.classes_))
        print("Importancia de las características (top 8):")
        for nombre, valor in self.importancias()[:8]:
            print(f"  {nombre:<12} {valor:.3f}")
        self.guardar()

        return True, (
            f"Árbol entrenado. Acierto en peligro: {self.metricas.get('dir_cercana_en_peligro', 0):.0%} | "
            f"Reacción: {retraso / 45 * 1000:.0f} ms | "
            f"Prof: {modelo.get_depth()} Hojas: {modelo.get_n_leaves()}"
        )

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
        """Probabilidad de cada una de las 9 acciones."""
        resultado = {a: 0.0 for a in NOMBRES_ACCIONES}
        if not self.entrenado:
            return resultado
        for clase, p in zip(self.modelo.classes_, self.modelo.predict_proba([vector])[0]):
            resultado[int(clase)] = float(p)
        return resultado

    # ------------------------------
    # EXPLICACIÓN
    # ------------------------------

    def importancias(self):
        pares = list(zip(NOMBRES_CARACTERISTICAS, self.modelo.feature_importances_))
        return sorted(pares, key=lambda p: p[1], reverse=True)

    def camino_decision(self, vector):
        arbol = self.modelo.tree_
        condiciones = []
        for nodo in self.modelo.decision_path([vector]).indices:
            if arbol.children_left[nodo] == arbol.children_right[nodo]:
                continue
            f = arbol.feature[nodo]
            u = arbol.threshold[nodo]
            signo = "<=" if vector[f] <= u else ">"
            condiciones.append(f"{NOMBRES_CARACTERISTICAS[f]} {signo} {u:.1f}")
        return condiciones

    def info_panel(self, vector):
        if not self.entrenado:
            return ["Sin entrenar (T en el menú)"]

        retraso = self.mejores_parametros.get("retraso_frames", 0)
        lineas = [
            f"Prof: {self.modelo.get_depth()}  Hojas: {self.modelo.get_n_leaves()}  Reacción: {retraso / 45 * 1000:.0f} ms",
            f"Acierto en peligro: {self.metricas.get('dir_cercana_en_peligro', 0):.0%}  "
            f"general: {self.metricas['direccion_cercana']:.0%}",
        ]
        if vector is not None:
            camino = self.camino_decision(vector)
            if len(camino) > 5:
                camino = camino[:2] + ["..."] + camino[-2:]
            lineas.append("Camino de la decisión:")
            lineas.extend("  " + c for c in camino)
        return lineas

    def generar_graficas(self) -> Tuple[bool, str]:
        if not self.entrenado:
            return False, "Primero entrena el árbol (T)."

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
        from sklearn.tree import plot_tree

        CARPETA_GRAFICAS.mkdir(exist_ok=True)
        clases = self.modelo.classes_
        nombres = [NOMBRES_ACCIONES[c] for c in clases]

        fig, ax = plt.subplots(figsize=(26, 12))
        plot_tree(self.modelo, feature_names=NOMBRES_CARACTERISTICAS, class_names=nombres,
                  filled=True, rounded=True, max_depth=3, fontsize=9, ax=ax)
        ax.set_title("Árbol de decisión (primeros 3 niveles; el completo está en reglas_arbol.txt)")
        fig.savefig(CARPETA_GRAFICAS / "arbol_decision.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

        pares = self.importancias()[:12]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh([p[0] for p in pares][::-1], [p[1] for p in pares][::-1], color="#2a9d8f")
        ax.set_xlabel("Importancia")
        ax.set_title("¿Qué datos usa más el árbol? (top 12)")
        fig.savefig(CARPETA_GRAFICAS / "importancia_caracteristicas.png", dpi=110, bbox_inches="tight")
        plt.close(fig)

        y_pred = self.modelo.predict(self._x_test)
        matriz = confusion_matrix(self._y_test, y_pred, labels=clases)
        fig, ax = plt.subplots(figsize=(8, 7))
        ConfusionMatrixDisplay(matriz, display_labels=nombres).plot(ax=ax, cmap="Greens", colorbar=False,
                                                                     xticks_rotation=45)
        ax.set_title("Matriz de confusión (bloques de prueba)")
        fig.savefig(CARPETA_GRAFICAS / "matriz_confusion.png", dpi=110, bbox_inches="tight")
        plt.close(fig)

        encabezado = (
            f"Mejores parámetros: {self.mejores_parametros}\n"
            + "\n".join(f"{k}: {v:.3f}" for k, v in self.metricas.items()) + "\n\n"
        )
        (CARPETA_GRAFICAS / "reglas_arbol.txt").write_text(
            encabezado + export_text(self.modelo, feature_names=NOMBRES_CARACTERISTICAS, decimals=1),
            encoding="utf-8",
        )
        return True, "Gráficas guardadas en la carpeta graficas/."
