from main import escenario_A, escenario_B, escenario_C
from runner import ejecutar_simulacion
from utils import guardar_historial_csv

def main():
    escenarios = [escenario_A(), escenario_B(), escenario_C()]
    for idx, (nombre, env, agente) in enumerate(escenarios, start=1):
        historial, evaluacion, registros = ejecutar_simulacion(nombre, env, agente, horas=72, verbose=False)
        archivo = f"hist_{chr(64+idx)}.csv"  # hist_A, hist_B, hist_C
        guardar_historial_csv(archivo, historial)
        print(f"Guardado {archivo} -> Score {evaluacion['score']}, agua usada {evaluacion['agua_L']:.1f} L")

if __name__ == "__main__":
    main()
