"""Generate a standalone aggregate-only dashboard for GitHub Pages."""
from pathlib import Path
import pandas as pd
import json
ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'reports/tables'
def get(name):return pd.read_csv(T/(name+'.csv'))
coef=get('modelos_logit')
effects=get('efectos_marginales')
effects=effects.query("modelo == 'M3_integrado'").merge(coef.query("modelo == 'M3_integrado'")[['variable','OR']],on='variable',validate='1:1')
data={
 'summary':get('resumen_ponderado').to_dict('records'),
 'modalidades':get('ahorro_18_mas').to_dict('records'),
 'groups':get('ahorro_por_grupo').to_dict('records'),
 'profiles':get('perfiles_financieros').to_dict('records'),
 'effects':effects.to_dict('records'),
 'ml':get('metricas_ml').to_dict('records'),
 'importance':get('importancia_permutacion').to_dict('records'),
 'calibration':get('calibracion_ml').query('n >= 20').to_dict('records'),
 'modelN':int(coef.query("modelo == 'M3_integrado'").n.iloc[0])
}
html=(ROOT/'dashboard/template.html').read_text(encoding='utf-8').replace('__DATA__',json.dumps(data,ensure_ascii=False,allow_nan=False).replace('</','<\\/'))
(ROOT/'docs/index.html').write_text(html,encoding='utf-8')
print('Dashboard agregado generado:',ROOT/'docs/index.html')
