from typing import List, Dict
from models import Entorno, AgenteRealista

def ejecutar_simulacion(nombre_escenario: str, env: Entorno, agente: AgenteRealista, horas: int = 48, verbose: bool = False):
    historial: List[Dict] = []
    registros: List[str] = []
    for t in range(horas):
        # lectura del sensor (con ruido)
        vwc_medida = env.sensores.lectura_humedad_ruidosa(sigma_rel=0.03)
        # decisión del agente
        accion = agente.decidir(env, vwc_medida)
        # aplicar acción y física de 1 hora
        pasos, agua_usada_L = env.paso(accion, incremento_hora=1)

        mm_actual = env.sensores.suelo_mm(env.suelo)
        awc = env.awc_mm
        t_baja_mm = env.wp_mm + agente.cultivo.fraccion_objetivo_baja * awc
        t_alta_mm = env.wp_mm + agente.cultivo.fraccion_objetivo_alta * awc

        registro = {
            'hora_indice': t,
            'tiempo_global_h': env.tiempo_h,
            'hora_dia': env.sensores.hora_dia,
            'vwc_true': round(env.sensores.vwc_true, 4),
            'suelo_mm': round(mm_actual, 2),
            'vwc_medida': round(vwc_medida, 4),
            'lloviendo': env.sensores.lloviendo,
            'tanque_litros': round(env.sensores.tanque_litros, 2),
            'accion': accion.get('tipo'),
            'detalles_accion': {k:v for k,v in accion.items() if k!='tipo'},
            'agua_usada_L': round(agua_usada_L, 2),
            't_baja_mm': round(t_baja_mm, 2),
            't_alta_mm': round(t_alta_mm, 2),
        }
        historial.append(registro)

        # registros para consola/GUI
        registros.append(f"H{t+1:02d} | Hora:{registro['hora_dia']:02d} | Suelo:{registro['suelo_mm']:06.2f} mm | Med:{registro['vwc_medida']:.4f} vwc | Lluvia:{registro['lloviendo']} | Tanque:{registro['tanque_litros']:.1f} L | Acción:{registro['accion']} | Agua:{registro['agua_usada_L']:.1f} L")
        for linea in pasos:
            registros.append("   > " + linea)
        if env.actuadores.alertas:
            for a in env.actuadores.alertas:
                registros.append("   [ALERTA] " + a)
            env.actuadores.alertas.clear()

        if verbose:
            print(registros[-1])
            for linea in pasos:
                print("    >", linea)

    evaluacion = agente.evaluar(historial)
    if verbose:
        print("\nResumen:", evaluacion)
    return historial, evaluacion, registros
