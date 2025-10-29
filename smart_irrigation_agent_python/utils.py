import csv
from typing import List, Dict

def guardar_historial_csv(ruta: str, historial: List[Dict]):
    claves = [
        'hora_indice','tiempo_global_h','hora_dia','vwc_true','suelo_mm','vwc_medida',
        'lloviendo','tanque_litros','accion','agua_usada_L','t_baja_mm','t_alta_mm'
    ]
    with open(ruta, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(claves)
        for h in historial:
            fila = [h.get(k, '') for k in claves]
            w.writerow(fila)
