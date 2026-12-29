# Racionalidad limitada, orientación temporal y comportamiento financiero en México
## Informe técnico de resultados — ENIF 2024
**Angel Vega-Santos · Versión 1.0.0**

### Resumen ejecutivo
Este análisis utiliza la ENIF 2024 (13,502 personas de 18+), reproduce las cuatro modalidades oficiales para 18–70 y estima relaciones entre ahorro y factores conductuales. El 64.21% de la población adulta reporta ahorro (IC 95%: 62.97–65.45). El Logit ponderado integrado (12,682 registros completos) encuentra relaciones positivas entre ahorro, conocimiento, planificación y separación del dinero, y negativa con orientación al presente. La insuficiencia económica mantiene una asociación negativa. La interacción planificación–insuficiencia no es concluyente. Segmentación ponderada identifica dos perfiles exploratorios; la tasa de ahorro es 59.70% versus 82.71%. En test por UPM, AUC del Logit integrado 0.7351 frente a 0.7011 del socioeconómico; Random Forest 0.7375, seleccionado por CV. No son resultados causales.

### Base analítica y método
Muestreo complejo: FAC_PER, 190 estratos y 2,164 pares estrato-UPM del marco observado. Se consideran edades desconocidas (código 98) como faltantes en regresión. Índices 0–100 de peso igual y casos completos. Ahorro formal e informal se deriva respetando filtros de productos. No se incorpora el ahorro a los predictores. Los índices no son escalas psicométricas validadas: alfa ponderada conocimiento 0.430, presente 0.432, planificación 0.587. Se realiza sensibilidad con reactivos directos y conocimiento objetivo. El análisis usa aproximación linealizada de conglomerados últimos con reemplazo; pruebas internas, falta contraste externo con software especializado. Véase docs/methodology.md.

### Resultados econométricos
| Factor | OR (IC 95%) | Efecto marginal promedio (pp) |
|---|---|---|
| Conocimiento (+25 puntos) | 1.211 (1.107–1.324) | +3.53 |
| Orientación al presente (+25 puntos) | 0.883 (0.835–0.934) | −2.30 |
| Planificación (+25 puntos) | 1.377 (1.291–1.470) | +5.91 |
| Separación del dinero (sí/no) | 1.771 (1.553–2.020) | +10.87 |
| Insuficiencia (sí/no) | 0.569 (0.505–0.642) | −10.67 |

M3 incorpora controles de edad, sexo, escolaridad, ocupación, insuficiencia, localidad y región. Todos los p de estas cinco variables <0.001, sin corrección por pruebas múltiples. M1 pseudo-R² 0.1028; M2 0.0966; M3 0.1477; M4 0.1478 (McFadden descriptivo). Interacción M4 p=0.451; no concluyente. Las cuatro pruebas de sensibilidad conservan asociaciones de signo esperado, sin garantizar identificación causal.

### Perfiles de comportamiento
| Perfil | n | Proporción ponderada | Conocimiento | Presente | Planificación | Ahorro |
|---|---:|---:|---:|---:|---:|---:|
| Menor planificación | 9,234 | 73.86% | 67.37 | 56.01 | 21.08 | 59.70% |
| Mayor planificación | 3,460 | 26.14% | 74.36 | 43.68 | 81.07 | 82.71% |

K-means ponderado: solución k=2, silueta aproximada 0.386, ARI estabilidad media 0.999. Diferencia observada de ahorro: 23.01 pp; sin intervalos inferenciales de cluster.

### Comparación predictiva
Se mantuvieron UPM separadas entre entrenamiento (10,038) y prueba (2,644). La selección del modelo se hace por CV agrupada de 4 folds en entrenamiento. Datos del mismo levantamiento, no predicción temporal.

| Modelo | AUC CV | AUC prueba | Exactitud | Brier |
|---|---:|---:|---:|---:|
| Referencia | .5000 | .5000 | .6812 | .2180 |
| Logit socioeconómico | .7133 | .7011 | .6957 | .1959 |
| Logit integrado | .7507 | .7351 | .7092 | .1864 |
| Random Forest | .7552 | .7375 | .7219 | .1851 |
| Gradient Boosting | .7449 | .7337 | .7127 | .1866 |

Random Forest presenta sensibilidad 88.67%, especificidad 36.97% a umbral 0.5 y exactitud balanceada 62.82%. La ventaja frente al Logit integrado es pequeña; no se probó una diferencia significativa. El Logit integrado mantiene ventajas de interpretación. Permutación predictiva: planificación caída media AUC .0260, separación .0237, edad .0201, escolaridad .0179; no se estimó SHAP.

### Discusión y conclusiones
El modelo integrado mejora el ajuste y la discriminación en comparación con la especificación solo socioeconómica. Los resultados son compatibles con la hipótesis de que las prácticas de administración y las actitudes declaradas se asocian con el ahorro, sin identificar mecanismos causales. La separación del dinero es una aproximación conductual, no prueba directa de contabilidad mental. Las restricciones económicas no son sustituidas por los indicadores de comportamiento. La auto-reporte, medición transversal, selección por casos completos, baja consistencia de índices, ausencia de ingreso total y limitaciones de generalización deben conservarse en cualquier manuscrito.

Para política pública, los hallazgos motivan evaluar intervenciones de planificación y educación financiera junto a restricciones de ingreso mediante diseños experimentales o longitudinales; no permiten afirmar eficacia de esas intervenciones.

### Reproducción y fuentes
Ejecutar src/analysis.py, src/machine_learning.py, dashboard/generate.py; microdatos originales no redistribuidos. Consultar docs/methodology.md y reports/tables para resultados completos. Dashboard: docs/index.html.
- INEGI y CNBV. ENIF 2024: https://www.inegi.org.mx/programas/enif/2024/
- Cuestionario: https://www.inegi.org.mx/contenidos/programas/enif/2024/doc/enif_2024_cuestionario.pdf
- Diccionario: https://www.inegi.org.mx/rnm/index.php/catalog/1081/data-dictionary/F42
- Diseño muestral: https://www.inegi.org.mx/contenidos/programas/enif/2024/doc/enif_2024_diseno_muestral.pdf

### Bibliografía teórica inicial
Simon, H. A. (1955). A behavioral model of rational choice. *The Quarterly Journal of Economics, 69*(1), 99–118.
Laibson, D. (1997). Golden eggs and hyperbolic discounting. *The Quarterly Journal of Economics, 112*(2), 443–477.
Thaler, R. H. (1999). Mental accounting matters. *Journal of Behavioral Decision Making, 12*(3), 183–206.
Lusardi, A., & Mitchell, O. S. (2014). The economic importance of financial literacy: Theory and evidence. *Journal of Economic Literature, 52*(1), 5–44.
OECD. (2022). *OECD/INFE toolkit for measuring financial literacy and financial inclusion 2022*. OECD Publishing.

Esta bibliografía inicial no sustituye una revisión sistemática de literatura. El informe es técnico, no un manuscrito sometido o aceptado.
