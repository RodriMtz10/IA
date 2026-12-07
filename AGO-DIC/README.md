# Proyectos AGO-DIC

Proyectos de la materia de Inteligencia Artificial del periodo agosto–diciembre. Cada proyecto está en su propia carpeta con su código, `requirements.txt`, `README.md` y documentación.

| # | Proyecto | Modelo | Carpeta |
|---|----------|--------|---------|
| 01 | Esquivar IA – Árbol de Decisión | `DecisionTreeClassifier` | [01_EsquivarIA_ArbolDecision](01_EsquivarIA_ArbolDecision/) |
| 02 | Esquivar IA – Red Neuronal | `MLPClassifier` | [02_EsquivarIA_RedNeuronal](02_EsquivarIA_RedNeuronal/) |

## Proyectos 01 y 02: el mismo juego, dos modelos

Ambos parten del cascarón del profesor (`juego_pygame_esquivar_centro.py`): el jugador se mueve en 8 direcciones esquivando 2 pelotas que rebotan y un ovni que lo persigue. Los dos usan exactamente el mismo juego, las mismas características y el mismo CSV; solo cambia `modelo_ia.py`. Para comparar con los mismos datos: exporta el CSV en uno (**C**), cópialo al otro y cárgalo (**L**).

| | Árbol de decisión | Red neuronal |
|---|---|---|
| Cómo decide | Preguntas sí/no en cadena (`libre_quieto <= 38`) | Capas de neuronas con ReLU y softmax |
| ¿Se puede explicar? | Sí: se ve el camino de la decisión | No directamente (caja negra) |
| Preprocesamiento | Ninguno | StandardScaler |
| Hiperparámetros probados | 24 combinaciones | 4 combinaciones + early stopping |
| En pantalla | Brújula + camino de la decisión | Brújula de probabilidades |
| Gráficas | Árbol, reglas, importancia, matriz de confusión | Curva de aprendizaje, importancia por permutación, matriz de confusión |
| Prueba (segundos por vida) | 20.0 s | 20.0 s |

Referencia de la prueba: quedarse quieto dura 1.5 s y el jugador imitado 7.7 s.

Ambos entrenan dando más peso a los momentos de peligro, sin los frames previos a cada choque y compensando el tiempo de reacción del jugador. Así, más datos hacen a la IA mejor y no más torpe (ver la documentación de cada proyecto).
