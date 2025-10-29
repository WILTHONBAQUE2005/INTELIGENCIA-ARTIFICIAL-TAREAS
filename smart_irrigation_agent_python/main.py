
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from models import ParametrosSuelo, ParametrosCultivo, SistemaRiego, Entorno, AgenteRealista
from runner import ejecutar_simulacion
from utils import guardar_historial_csv

# Definición de escenarios
def escenario_A():
    suelo = ParametrosSuelo(profundidad_raiz_m=0.3, capacidad_campo=0.30, punto_marchitez=0.12)
    cultivo = ParametrosCultivo(kc=1.0, fraccion_objetivo_baja=0.5, fraccion_objetivo_alta=0.8)
    sistema = SistemaRiego(area_m2=1000.0, flujo_lph=800.0, eficiencia=0.75, mm_min_evento=5.0, mm_max_evento=25.0, area_captacion_m2=300.0)
    env = Entorno(suelo, cultivo, sistema, vwc_inicial=0.20, lloviendo_inicial=False, tanque_inicial=10000.0, pet_diario_mm=6.0, prob_lluvia_hora=0.02, lambda_lluvia_mm=6.0)
    agente = AgenteRealista(suelo, cultivo, sistema, umbral_alerta_tanque_L=500.0, horizonte_horas=6, umbral_prob_lluvia=0.5)
    return "Seco - Tanque suficiente (A)", env, agente

def escenario_B():
    suelo = ParametrosSuelo(profundidad_raiz_m=0.35, capacidad_campo=0.33, punto_marchitez=0.14)
    cultivo = ParametrosCultivo(kc=0.85, fraccion_objetivo_baja=0.5, fraccion_objetivo_alta=0.8)
    sistema = SistemaRiego(area_m2=1000.0, flujo_lph=600.0, eficiencia=0.78, mm_min_evento=4.0, mm_max_evento=30.0, area_captacion_m2=500.0)
    env = Entorno(suelo, cultivo, sistema, vwc_inicial=0.28, lloviendo_inicial=True, tanque_inicial=7000.0, pet_diario_mm=4.0, prob_lluvia_hora=0.20, lambda_lluvia_mm=8.0)
    agente = AgenteRealista(suelo, cultivo, sistema, umbral_alerta_tanque_L=400.0, horizonte_horas=12, umbral_prob_lluvia=0.4)
    return "Lluvioso - intermitente (B)", env, agente

def escenario_C():
    suelo = ParametrosSuelo(profundidad_raiz_m=0.25, capacidad_campo=0.28, punto_marchitez=0.11)
    cultivo = ParametrosCultivo(kc=0.9, fraccion_objetivo_baja=0.5, fraccion_objetivo_alta=0.8)
    sistema = SistemaRiego(area_m2=800.0, flujo_lph=300.0, eficiencia=0.7, mm_min_evento=5.0, mm_max_evento=20.0, area_captacion_m2=150.0)
    env = Entorno(suelo, cultivo, sistema, vwc_inicial=0.22, lloviendo_inicial=False, tanque_inicial=200.0, pet_diario_mm=5.0, prob_lluvia_hora=0.01, lambda_lluvia_mm=4.0)
    agente = AgenteRealista(suelo, cultivo, sistema, umbral_alerta_tanque_L=100.0, horizonte_horas=6, umbral_prob_lluvia=0.3)
    return "Seco - Tanque bajo (C)", env, agente

class Aplicacion(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Agente Racional de Riego - Realista (ES)")
        self.geometry("960x700")
        self.resizable(False, False)

        # controles superiores
        frm = ttk.Frame(self)
        frm.pack(side=tk.TOP, fill=tk.X, padx=8, pady=6)

        ttk.Label(frm, text="Escenario:").pack(side=tk.LEFT, padx=(0,6))
        self.combo = ttk.Combobox(frm, values=[
            "Seco - Tanque suficiente (A)",
            "Lluvioso - intermitente (B)",
            "Seco - Tanque bajo (C)"
        ], state="readonly", width=36)
        self.combo.current(0)
        self.combo.pack(side=tk.LEFT)

        ttk.Label(frm, text="Horas:").pack(side=tk.LEFT, padx=(12,6))
        self.spin = tk.Spinbox(frm, from_=1, to=168, width=6)
        self.spin.delete(0, "end")
        self.spin.insert(0, "72")
        self.spin.pack(side=tk.LEFT)

        ttk.Button(frm, text="Ejecutar", command=self.ejecutar).pack(side=tk.LEFT, padx=8)
        ttk.Button(frm, text="Exportar CSV", command=self.exportar_csv).pack(side=tk.LEFT, padx=8)
        ttk.Button(frm, text="Ejecutar 3 escenarios (auto)", command=self.ejecutar_todos_guardar).pack(side=tk.LEFT, padx=8)

        # tabla de historial
        cols = ('H','Suelo_mm','VWC_medida','Lluvia','Tanque_L','Accion','AguaUsada_L','T_baja_mm','T_alta_mm')
        self.tree = ttk.Treeview(self, columns=cols, show='headings', height=18)
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=110, anchor=tk.CENTER)
        self.tree.pack(side=tk.TOP, fill=tk.BOTH, padx=8, pady=(6,0))

        ttk.Label(self, text="Registros:").pack(side=tk.TOP, anchor=tk.W, padx=8, pady=(8,0))
        self.txt = tk.Text(self, height=12, wrap='word')
        self.txt.pack(side=tk.TOP, fill=tk.BOTH, padx=8, pady=4)

        self.ultimo_historial = []

    def ejecutar(self):
        sel = self.combo.get()
        horas = int(self.spin.get())
        if sel.startswith("Seco - Tanque suficiente"):
            nombre, env, agente = escenario_A()
        elif sel.startswith("Lluvioso"):
            nombre, env, agente = escenario_B()
        else:
            nombre, env, agente = escenario_C()

        historial, evaluacion, registros = ejecutar_simulacion(nombre, env, agente, horas=horas, verbose=False)
        self.ultimo_historial = historial

        # llenar tabla
        for i in self.tree.get_children():
            self.tree.delete(i)
        for h in historial:
            self.tree.insert('', tk.END, values=(h['hora_indice'], h['suelo_mm'], h['vwc_medida'], h['lloviendo'], h['tanque_litros'], h['accion'], h['agua_usada_L'], h['t_baja_mm'], h['t_alta_mm']))

        self.txt.delete('1.0', tk.END)
        self.txt.insert(tk.END, f"Resumen: score {evaluacion['score']} | horas en rango {evaluacion['horas_en_rango']}/{evaluacion['total_horas']} | agua usada {evaluacion['agua_L']:.1f} L\n\n")
        for linea in registros:
            self.txt.insert(tk.END, linea + "\n")

    def exportar_csv(self):
        if not self.ultimo_historial:
            messagebox.showinfo("Exportar CSV", "Ejecuta una simulación primero.")
            return
        ruta = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files","*.csv")], initialfile="historial.csv")
        if not ruta:
            return
        guardar_historial_csv(ruta, self.ultimo_historial)
        messagebox.showinfo("Exportar CSV", f"CSV guardado en: {ruta}")

    def ejecutar_todos_guardar(self):
        carpeta = filedialog.askdirectory()
        if not carpeta:
            return
        escenarios = [escenario_A(), escenario_B(), escenario_C()]
        for idx, (nombre, env, agente) in enumerate(escenarios, start=1):
            historial, evaluacion, registros = ejecutar_simulacion(nombre, env, agente, horas=72, verbose=False)
            ruta = f"{carpeta}/hist_{idx}.csv"
            guardar_historial_csv(ruta, historial)
        messagebox.showinfo("Auto-ejecución", f"Archivos guardados en {carpeta} como hist_1/2/3.csv")

if __name__ == "__main__":
    app = Aplicacion()
    app.mainloop()
