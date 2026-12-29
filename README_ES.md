# Racionalidad económica y decisiones financieras en México
**Autor:** Angel Vega-Santos

## Fase 1: auditoría y validación
Se revisaron los microdatos de la ENIF 2024, se comprobó la unicidad de las llaves y se reconstruyeron las modalidades de ahorro. Las estimaciones ponderadas para la población de 18 a 70 años coinciden con las cifras oficiales redondeadas a un decimal.

## Reproducción
Descarga el ZIP CSV original desde [INEGI](https://www.inegi.org.mx/programas/enif/2024/) y guárdalo en `data/raw/enif_2024_bd_csv.zip` sin descomprimir. Instala con `pip install -r requirements.txt`, abre `jupyter notebook notebooks/01_data_audit.ipynb` y ejecuta las celdas. El archivo original no se incluye en el paquete. Se entregan solo resultados agregados.

## Próximas etapas
- Codificación y construcción de indicadores.
- Análisis exploratorio ponderado.
- Inferencia que respete el diseño muestral.
- Modelos econométricos, sensibilidad y predicción.

No se presentan aún asociaciones ajustadas, causalidad ni intervalos de confianza. El modelo analítico está en desarrollo.

## Fase 2: base analítica y modelos ponderados
Ejecuta `python src/analysis.py` o `notebooks/02_base_analitica_y_modelos.ipynb`. Esto genera la base local, excluida por .gitignore, tablas agregadas y gráficas. Se estiman ocho especificaciones Logit ponderadas; la varianza usa linealización por conglomerados últimos y estratos, reteniendo el listado completo de UPM aun para los dominios analíticos. Pruebas: `python -m unittest discover -s tests -v`.

Resultados no causales. Los índices son compuestos exploratorios con confiabilidad limitada; véase sensibilidad por reactivos. La muestra común M1–M4 es 12,682; 820 casos excluidos por faltantes. El modelo nacional usa insuficiencia de ingreso, no ingreso total. El modelo S3 utiliza ingreso laboral en el universo ocupacional disponible.

## Fase 3: perfiles, predicción y dashboard (v1.0.0)
Una vez ejecutadas las fases anteriores:
```bash
python src/machine_learning.py
python dashboard/generate.py
python -m unittest discover -s tests -v
```
Abre `docs/index.html` en un navegador. Es un panel autónomo, con filtros, gráficas y descargas de tablas agregadas. Para GitHub Pages: **Settings → Pages → Deploy from a branch → main → /docs**. No subas los microdatos ni `data/processed/`. La carpeta pública solo contiene código y resultados agregados.

K-means con factores de expansión, sin el resultado de ahorro; se seleccionan dos perfiles exploratorios. Predicción con separación por pares estrato-UPM y validación cruzada agrupada en cuatro folds. Random Forest seleccionado por AUC de validación, con resultados de prueba cercanos a Logit integrado. Se usa importancia por permutación (20 repeticiones); no SHAP. El panel se verificó en un DOM simulado, no en navegador real por falta de binario funcional. Consulta el [informe de resultados](reports/informe_resultados.md) y las limitaciones.
