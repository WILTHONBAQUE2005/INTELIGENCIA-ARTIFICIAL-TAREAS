from dataclasses import dataclass, field
from typing import List, Dict, Optional
import random
import math

# semilla por reproducibilidad (opcional)
random.seed(42)

# ---------- Parámetros ----------
@dataclass
class ParametrosSuelo:
    profundidad_raiz_m: float = 0.30
    porosidad: float = 0.45
    capacidad_campo: float = 0.30    # VWC en capacidad de campo (m3/m3)
    punto_marchitez: float = 0.12    # VWC en punto de marchitez (m3/m3)
    densidad_aparente: float = 1.3

    @property
    def agua_disponible(self) -> float:
        return max(0.0, self.capacidad_campo - self.punto_marchitez)

@dataclass
class ParametrosCultivo:
    kc: float = 0.9
    fraccion_min_permitida: float = 0.3
    fraccion_objetivo_baja: float = 0.5
    fraccion_objetivo_alta: float = 0.8

@dataclass
class SistemaRiego:
    area_m2: float = 1000.0
    flujo_lph: float = 500.0
    eficiencia: float = 0.75
    mm_min_evento: float = 5.0
    mm_max_evento: float = 30.0
    prob_fallo_actuador: float = 0.01
    area_captacion_m2: float = 200.0
    eficiencia_captacion: float = 0.8

# ---------- Sensores y actuadores ----------
@dataclass
class Sensores:
    vwc_true: float           # contenido volumétrico de agua real (m3/m3)
    lloviendo: bool
    tanque_litros: float
    hora_dia: int = 6         # 0..23

    def suelo_mm(self, suelo: ParametrosSuelo) -> float:
        return self.vwc_true * suelo.profundidad_raiz_m * 1000.0

    def set_suelo_desde_mm(self, mm: float, suelo: ParametrosSuelo):
        vwc = mm / (suelo.profundidad_raiz_m * 1000.0)
        self.vwc_true = max(0.0, min(1.0, vwc))

    def lectura_humedad_ruidosa(self, sigma_rel: float = 0.02) -> float:
        ruido = random.gauss(0.0, sigma_rel * max(1e-3, self.vwc_true))
        medido = self.vwc_true + ruido
        return max(0.0, min(1.0, medido))

@dataclass
class Actuadores:
    valvula_abierta: bool = False
    alertas: List[str] = field(default_factory=list)

    def enviar_alerta(self, msg: str):
        self.alertas.append(msg)

# ---------- Entorno ----------
class Entorno:
    def __init__(self,
                 suelo: ParametrosSuelo,
                 cultivo: ParametrosCultivo,
                 sistema: SistemaRiego,
                 vwc_inicial: float,
                 lloviendo_inicial: bool,
                 tanque_inicial: float,
                 pet_diario_mm: float = 4.0,
                 prob_lluvia_hora: float = 0.03,
                 lambda_lluvia_mm: float = 5.0):
        self.suelo = suelo
        self.cultivo = cultivo
        self.sistema = sistema
        self.sensores = Sensores(vwc_true=vwc_inicial, lloviendo=lloviendo_inicial, tanque_litros=tanque_inicial, hora_dia=6)
        self.actuadores = Actuadores()
        self.pet_diario_mm = pet_diario_mm
        self.prob_lluvia_hora = prob_lluvia_hora
        self.lambda_lluvia_mm = lambda_lluvia_mm
        self.tiempo_h = 0

        # derivados en mm en la zona radicular
        self.fc_mm = self.suelo.capacidad_campo * self.suelo.profundidad_raiz_m * 1000.0
        self.wp_mm = self.suelo.punto_marchitez * self.suelo.profundidad_raiz_m * 1000.0
        self.awc_mm = max(0.0, self.fc_mm - self.wp_mm)

    @staticmethod
    def fraccion_horaria(hora: int) -> float:
        # curva diurna simple (pico a las 14 h)
        pico = 14
        val = max(0.0, math.cos((hora - pico) / 24.0 * 2 * math.pi))
        return val

    def pet_horaria_mm(self, hora: int) -> float:
        base = [self.fraccion_horaria(h) for h in range(24)]
        s = sum(base)
        frac = base[hora % 24] / s if s > 0 else 1.0/24.0
        return self.pet_diario_mm * frac * self.cultivo.kc

    def _simular_lluvia_hora(self):
        if random.random() < self.prob_lluvia_hora:
            cantidad = random.expovariate(1.0 / max(1e-6, self.lambda_lluvia_mm))
            return True, cantidad
        return False, 0.0

    def paso(self, accion: Dict, incremento_hora: int = 1):
        """
        Aplica la acción (dict) y avanza el entorno 'incremento_hora' horas.
        Acciones: {'tipo': 'regar'|'saltar'|'alerta'|'modo', ...}
        """
        registros = []
        agua_usada_L = 0.0

        # 1) lluvia estocástica
        llovio, mm_lluvia = self._simular_lluvia_hora()
        self.sensores.lloviendo = llovio
        if llovio:
            añadido_mm = mm_lluvia
            mm_actual = self.sensores.suelo_mm(self.suelo)
            mm_nuevo = mm_actual + añadido_mm
            self.sensores.set_suelo_desde_mm(mm_nuevo, self.suelo)
            registros.append(f"Lluvia: {añadido_mm:.2f} mm -> suelo {mm_nuevo:.2f} mm")
            captados_L = mm_lluvia * self.sistema.area_captacion_m2 * self.sistema.eficiencia_captacion
            if captados_L > 0:
                self.sensores.tanque_litros += captados_L
                registros.append(f"Captación: +{captados_L:.1f} L al tanque (nivel {self.sensores.tanque_litros:.1f} L)")

        # 2) procesar acción del agente
        tipo = accion.get("tipo", "saltar")
        if tipo == "regar":
            dur_h = int(accion.get("duracion", 1))
            solicitado_L = dur_h * self.sistema.flujo_lph
            disponible_L = min(self.sensores.tanque_litros, solicitado_L)
            # posible fallo del actuador
            if random.random() < self.sistema.prob_fallo_actuador:
                registros.append("Fallo del actuador: la válvula no abrió")
                disponible_L = 0.0
            if disponible_L <= 0.0:
                self.actuadores.enviar_alerta("Tanque vacío o fallo — no se pudo regar")
            else:
                aplicado_L = disponible_L * self.sistema.eficiencia
                mm_agregado = aplicado_L / self.sistema.area_m2
                mm_a_sumar = min(self.sistema.mm_max_evento, max(self.sistema.mm_min_evento, mm_agregado))
                litros_efectivos = mm_a_sumar * self.sistema.area_m2 / self.sistema.eficiencia
                litros_efectivos = min(litros_efectivos, self.sensores.tanque_litros)
                self.sensores.tanque_litros -= litros_efectivos
                mm_actual2 = self.sensores.suelo_mm(self.suelo)
                mm_nuevo2 = mm_actual2 + mm_a_sumar
                self.sensores.set_suelo_desde_mm(mm_nuevo2, self.suelo)
                agua_usada_L += litros_efectivos
                registros.append(f"Riego: solicitado {solicitado_L:.1f} L, usado {litros_efectivos:.1f} L -> +{mm_a_sumar:.2f} mm suelo ({mm_nuevo2:.2f} mm)")
        elif tipo == "alerta":
            msg = accion.get("msg", "Alerta del agente")
            self.actuadores.enviar_alerta(msg)
            registros.append(f"Alerta: {msg}")
        elif tipo == "modo":
            registros.append(f"Modo cambiado a: {accion.get('modo','normal')}")
        else:
            registros.append("Sin riego esta hora (saltar)")

        # 3) evapotranspiración (ET)
        et_mm = self.pet_horaria_mm(self.sensores.hora_dia)
        mm_actual3 = self.sensores.suelo_mm(self.suelo)
        disponible_sobre_wp = max(0.0, mm_actual3 - self.wp_mm)
        et_real = min(et_mm, disponible_sobre_wp)
        mm_final = max(0.0, mm_actual3 - et_real)
        self.sensores.set_suelo_desde_mm(mm_final, self.suelo)
        registros.append(f"ET: PET_h={et_mm:.2f} mm -> actual {et_real:.2f} mm; suelo {mm_final:.2f} mm")

        # 4) avanzar tiempo
        self.tiempo_h += incremento_hora
        self.sensores.hora_dia = (self.sensores.hora_dia + incremento_hora) % 24

        return registros, agua_usada_L

class AgenteRealista:
    def __init__(self,
                 suelo: ParametrosSuelo,
                 cultivo: ParametrosCultivo,
                 sistema: SistemaRiego,
                 umbral_alerta_tanque_L: float = 50.0,
                 horizonte_horas: int = 6,
                 umbral_prob_lluvia: float = 0.4):
        self.suelo = suelo
        self.cultivo = cultivo
        self.sistema = sistema
        self.umbral_alerta_tanque_L = umbral_alerta_tanque_L
        self.horizonte_horas = horizonte_horas
        self.umbral_prob_lluvia = umbral_prob_lluvia
        self.acciones = []

    def probabilidad_lluvia_horizonte(self, env: Entorno, h: int) -> float:
        p = env.prob_lluvia_hora
        return 1.0 - (1.0 - p) ** h

    def decidir(self, env: Entorno, vwc_medida: float) -> Dict:
        sensores = env.sensores
        tanque = sensores.tanque_litros
        if tanque < self.umbral_alerta_tanque_L:
            return {'tipo': 'alerta', 'msg': f'Tanque bajo: {tanque:.1f} L'}

        mm_actual = vwc_medida * env.suelo.profundidad_raiz_m * 1000.0
        awc = env.awc_mm
        t_baja_mm = env.wp_mm + self.cultivo.fraccion_objetivo_baja * awc
        t_alta_mm = env.wp_mm + self.cultivo.fraccion_objetivo_alta * awc
        t_medio_mm = (t_baja_mm + t_alta_mm) / 2.0
        min_permitido_mm = env.wp_mm + self.cultivo.fraccion_min_permitida * awc
        prob_lluvia = self.probabilidad_lluvia_horizonte(env, self.horizonte_horas)

        # reglas
        if mm_actual < min_permitido_mm:
            need_mm = max(0.0, t_medio_mm - mm_actual)
            need_mm = min(need_mm, self.sistema.mm_max_evento)
            need_L = need_mm * self.sistema.area_m2 / self.sistema.eficiencia
            dur = max(1, math.ceil(need_L / self.sistema.flujo_lph))
            self.acciones.append(('emergencia', need_mm, dur))
            return {'tipo': 'regar', 'duracion': dur}

        if t_baja_mm <= mm_actual <= t_alta_mm:
            return {'tipo': 'saltar'}

        if mm_actual < t_baja_mm:
            if prob_lluvia >= self.umbral_prob_lluvia:
                # esperamos lluvia
                return {'tipo': 'saltar'}
            else:
                need_mm = t_medio_mm - mm_actual
                need_mm = min(self.sistema.mm_max_evento, max(self.sistema.mm_min_evento, need_mm))
                need_L = need_mm * self.sistema.area_m2 / self.sistema.eficiencia
                dur = max(1, math.ceil(need_L / self.sistema.flujo_lph))
                self.acciones.append(('normal', need_mm, dur))
                return {'tipo': 'regar', 'duracion': dur}

        if mm_actual > t_alta_mm:
            return {'tipo': 'modo', 'modo': 'conservar'}

        return {'tipo': 'saltar'}

    def evaluar(self, historial: List[Dict]) -> Dict:
        horas_en_rango = sum(1 for h in historial if h['suelo_mm'] >= h['t_baja_mm'] and h['suelo_mm'] <= h['t_alta_mm'])
        total = len(historial)
        agua = sum(h['agua_usada_L'] for h in historial)
        alertas_tanque = sum(1 for h in historial if h['tanque_litros'] < self.umbral_alerta_tanque_L)
        score = (horas_en_rango / (total + 1e-6)) * 100.0 - 0.01 * agua - 5.0 * alertas_tanque
        return {'score': round(score,2), 'horas_en_rango': horas_en_rango, 'total_horas': total, 'agua_L': agua, 'alertas_tanque': alertas_tanque}
