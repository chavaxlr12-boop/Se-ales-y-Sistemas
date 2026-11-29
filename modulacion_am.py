"""
Sistema de Modulación en Amplitud (AM) – Simulación y análisis
==============================================================

Autor:   Salvador Muñoz Hernandez
Materia: Señales y Sistemas

Este script implementa un sistema AM de doble banda lateral con portadora
(AM-DSB-FC, la AM "comercial") y estudia cómo se comporta la señal en
distintos escenarios de comunicación:

    1. Definición de la señal de entrada (mensaje de baja frecuencia)
    2. Implementación de la modulación (mensaje x portadora)
    3. Visualización de la señal modulada (tiempo y frecuencia)
    4. Análisis de ruido (AWGN con distintas SNR)
    5. Análisis de atenuación (pérdida en el canal)
    6. Análisis de distorsión (amplificador no lineal y sobremodulación)
    7. Demodulación y métricas de desempeño

Todas las figuras se guardan en la carpeta ``figuras/`` y las métricas en
``resultados.csv``.

Uso:
    python modulacion_am.py            # genera figuras y resultados
    python modulacion_am.py --mostrar  # además abre las ventanas de gráficas

Requisitos: numpy, scipy, matplotlib (ver requirements.txt)
"""

import argparse
import csv
import os

import matplotlib
import numpy as np
from scipy.signal import butter, filtfilt, hilbert

# ---------------------------------------------------------------------------
# Parámetros globales de la simulación
# ---------------------------------------------------------------------------
FS = 200_000          # Frecuencia de muestreo [Hz]  (>> 2*fc, cumple Nyquist)
DURACION = 0.05       # Duración de la simulación [s]
FC = 10_000           # Frecuencia de la portadora [Hz]
AC = 1.0              # Amplitud de la portadora
F1, F2 = 500, 1_200   # Tonos que componen el mensaje [Hz]
M_INDEX = 0.7         # Índice de modulación (0 < m <= 1 evita sobremodulación)
SEMILLA = 42          # Semilla para que el ruido sea reproducible

CARPETA_FIG = "figuras"
VENTANA_T = 0.005     # Ventana de tiempo que se muestra en las gráficas [s]
T0_VENTANA = 0.010    # Inicio de la ventana (evita el transitorio de los filtros)

rng = np.random.default_rng(SEMILLA)
t = np.arange(0, DURACION, 1 / FS)          # Vector de tiempo


# ===========================================================================
# 1. DEFINICIÓN DE LA SEÑAL DE ENTRADA
# ===========================================================================
def generar_mensaje(t):
    """Mensaje de baja frecuencia: suma de dos tonos normalizada a |m(t)| <= 1.

    Usar dos tonos (en lugar de uno) permite ver con claridad las dos bandas
    laterales en el espectro y hace más evidente la distorsión.
    """
    m = 0.6 * np.cos(2 * np.pi * F1 * t) + 0.4 * np.sin(2 * np.pi * F2 * t)
    return m / np.max(np.abs(m))


# ===========================================================================
# 2. IMPLEMENTACIÓN DE LA MODULACIÓN
# ===========================================================================
def portadora(t, fc=FC, ac=AC):
    """Portadora sinusoidal de alta frecuencia c(t) = Ac·cos(2π·fc·t)."""
    return ac * np.cos(2 * np.pi * fc * t)


def modular_am(mensaje, t, m=M_INDEX, fc=FC, ac=AC):
    """Modulación AM-DSB-FC.

        s(t) = Ac · [1 + m·x(t)] · cos(2π·fc·t)

    La envolvente 1 + m·x(t) se *multiplica* por la portadora: esa
    multiplicación traslada el espectro del mensaje alrededor de ±fc.
    """
    return (1 + m * mensaje) * portadora(t, fc, ac)


def modular_dsb_sc(mensaje, t, fc=FC, ac=AC):
    """Producto directo mensaje × portadora (DSB con portadora suprimida).

    Se incluye para comparar: es la "multiplicación pura" que pide la
    actividad, pero sin portadora no puede demodularse con un detector
    de envolvente.
    """
    return mensaje * portadora(t, fc, ac)


# ===========================================================================
# 3. DEMODULACIÓN (receptor)
# ===========================================================================
def filtro_pasabajas(x, fcorte=3_000, orden=6):
    """Filtro Butterworth pasa-bajas de fase cero (filtfilt)."""
    b, a = butter(orden, fcorte / (FS / 2), btype="low")
    return filtfilt(b, a, x)


def demodular_envolvente(s, m=M_INDEX, ac=AC):
    """Detector de envolvente: |señal analítica| -> quitar DC -> escalar.

    Es el receptor barato de la radio AM. Solo funciona si m <= 1.
    """
    envolvente = np.abs(hilbert(s))
    envolvente = filtro_pasabajas(envolvente)
    return (envolvente - np.mean(envolvente)) / (m * ac)


def demodular_coherente(s, t, m=M_INDEX, fc=FC, ac=AC):
    """Detector coherente: multiplicar por la portadora local y filtrar.

    s(t)·cos(ωc t) = ½Ac[1+m x(t)] + términos en 2fc  -> el LPF deja ½Ac[1+m x].
    """
    mezcla = s * np.cos(2 * np.pi * fc * t)
    banda_base = 2 * filtro_pasabajas(mezcla)
    return (banda_base - np.mean(banda_base)) / (m * ac)


# ===========================================================================
# 4. CANAL: ruido, atenuación y distorsión
# ===========================================================================
def agregar_ruido(s, snr_db):
    """Agrega ruido blanco gaussiano (AWGN) para una SNR dada en dB.

    SNR = P_señal / P_ruido  ->  P_ruido = P_señal / 10^(SNR/10)
    """
    p_senal = np.mean(s ** 2)
    p_ruido = p_senal / (10 ** (snr_db / 10))
    return s + rng.normal(0, np.sqrt(p_ruido), size=s.shape)


def canal_con_atenuacion(s, atenuacion_db, p_ruido):
    """Canal con pérdida de trayecto y ruido de potencia FIJA en el receptor.

    El ruido térmico del receptor no depende de la distancia, pero la señal
    sí se atenúa; por eso la SNR efectiva cae dB a dB con la atenuación.
    """
    alfa = 10 ** (-atenuacion_db / 20)            # Ganancia en amplitud
    return alfa * s + rng.normal(0, np.sqrt(p_ruido), size=s.shape), alfa


def amplificador_no_lineal(s, a2=0.0, a3=0.0, recorte=None):
    """Modelo de amplificador no lineal: y = x + a2·x² + a3·x³ (+ recorte).

    a2, a3 generan armónicos en 2fc, 3fc y productos de intermodulación
    que caen dentro de la banda del mensaje. ``recorte`` simula saturación.
    """
    y = s + a2 * s ** 2 + a3 * s ** 3
    if recorte is not None:
        y = np.clip(y, -recorte, recorte)
    return y


# ===========================================================================
# 5. MÉTRICAS DE DESEMPEÑO
# ===========================================================================
def metricas(original, recuperada):
    """Compara el mensaje original con el recuperado por el receptor.

    - Correlación: 1 = forma idéntica.
    - NMSE [dB]: error cuadrático medio normalizado (más negativo = mejor).
    - SNR de salida [dB]: potencia del mensaje / potencia del error.
    Se recortan los bordes para evitar el transitorio de los filtros.
    """
    b = int(0.002 * FS)
    o, r = original[b:-b], recuperada[b:-b]
    error = r - o
    corr = np.corrcoef(o, r)[0, 1]
    nmse = 10 * np.log10(np.mean(error ** 2) / np.mean(o ** 2))
    return {"correlacion": corr, "nmse_db": nmse, "snr_salida_db": -nmse}


def espectro(x):
    """Espectro de amplitud de un solo lado (FFT con ventana de Hann)."""
    n = len(x)
    ventana = np.hanning(n)
    X = np.fft.rfft(x * ventana)
    f = np.fft.rfftfreq(n, 1 / FS)
    mag = 2 * np.abs(X) / np.sum(ventana)
    return f, mag


# ===========================================================================
# 6. VISUALIZACIÓN
# ===========================================================================
def configurar_estilo():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "axes.grid": True,
        "grid.alpha": 0.3, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 10,
    })


def guardar(fig, nombre):
    os.makedirs(CARPETA_FIG, exist_ok=True)
    ruta = os.path.join(CARPETA_FIG, nombre)
    fig.tight_layout()
    fig.savefig(ruta)
    print(f"  [figura] {ruta}")


def ventana(t, factor=1):
    """Índices de la ventana de tiempo que se grafica."""
    return (t >= T0_VENTANA) & (t < T0_VENTANA + factor * VENTANA_T)


def ms(t):
    return t * 1e3


def graficar_mensaje(t, x):
    idx = ventana(t, 2)
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.5))
    ax[0].plot(ms(t[idx]), x[idx], color="C0")
    ax[0].set(title="Señal de información x(t) – antes de modular",
              xlabel="Tiempo [ms]", ylabel="Amplitud")
    f, X = espectro(x)
    ax[1].plot(f / 1e3, X, color="C0")
    ax[1].set(title="Espectro del mensaje", xlabel="Frecuencia [kHz]",
              ylabel="|X(f)|", xlim=(0, 3))
    guardar(fig, "01_mensaje.png")


def graficar_modulacion(t, x, c, s, s_sc):
    idx = ventana(t)
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(ms(t[idx]), x[idx], color="C0")
    ax[0].set(title="Mensaje x(t)", ylabel="Amplitud")
    ax[1].plot(ms(t[idx]), c[idx], color="C2", lw=0.8)
    ax[1].set(title=f"Portadora c(t)  (fc = {FC/1e3:.0f} kHz)", ylabel="Amplitud")
    ax[2].plot(ms(t[idx]), s[idx], color="C1", lw=0.8, label="s(t) AM")
    env = AC * (1 + M_INDEX * x[idx])
    ax[2].plot(ms(t[idx]), env, "k--", lw=1.2, label="Envolvente")
    ax[2].plot(ms(t[idx]), -env, "k--", lw=1.2)
    ax[2].set(title=f"Señal AM modulada (m = {M_INDEX})",
              xlabel="Tiempo [ms]", ylabel="Amplitud")
    ax[2].legend(loc="upper right")
    guardar(fig, "02_modulacion_tiempo.png")

    # Comparación AM vs DSB-SC (multiplicación pura)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(ms(t[idx]), s[idx], color="C1", lw=0.8)
    ax[0].set(title="AM con portadora: envolvente = mensaje",
              xlabel="Tiempo [ms]")
    ax[1].plot(ms(t[idx]), s_sc[idx], color="C4", lw=0.8)
    ax[1].plot(ms(t[idx]), x[idx], "k--", lw=1)
    ax[1].set(title="DSB-SC (x·c): la envolvente se invierte",
              xlabel="Tiempo [ms]")
    guardar(fig, "03_am_vs_dsbsc.png")


def graficar_espectro_am(s):
    f, S = espectro(s)
    fig, ax = plt.subplots(2, 1, figsize=(9, 6))
    ax[0].plot(f / 1e3, S, color="C1")
    ax[0].set(title="Espectro de la señal AM", xlabel="Frecuencia [kHz]",
              ylabel="|S(f)|", xlim=(0, 25))
    ax[1].plot(f / 1e3, S, color="C1")
    ax[1].set(title="Detalle alrededor de fc: portadora + bandas laterales",
              xlabel="Frecuencia [kHz]", ylabel="|S(f)|",
              xlim=((FC - 2000) / 1e3, (FC + 2000) / 1e3))
    for fl in (FC - F2, FC - F1, FC + F1, FC + F2):
        ax[1].axvline(fl / 1e3, color="gray", ls=":", lw=0.8)
    ax[1].annotate("Portadora", (FC / 1e3, AC), textcoords="offset points",
                   xytext=(10, -10))
    ax[1].text((FC - 1800) / 1e3, 0.3, "BLI", color="gray")
    ax[1].text((FC + 1350) / 1e3, 0.3, "BLS", color="gray")
    guardar(fig, "04_modulacion_frecuencia.png")


def graficar_ruido(t, x, s, niveles_snr):
    idx = ventana(t)
    n = len(niveles_snr)
    fig, ax = plt.subplots(n, 3, figsize=(13, 2.5 * n))
    filas = []
    for i, snr in enumerate(niveles_snr):
        r = agregar_ruido(s, snr)
        x_env = demodular_envolvente(r)
        x_coh = demodular_coherente(r, t)
        m_env, m_coh = metricas(x, x_env), metricas(x, x_coh)
        filas.append(("ruido", f"SNR={snr} dB", m_env, m_coh))

        ax[i, 0].plot(ms(t[idx]), r[idx], color="C1", lw=0.6)
        ax[i, 0].set(ylabel=f"SNR {snr} dB")
        f, R = espectro(r)
        ax[i, 1].semilogy(f / 1e3, R + 1e-6, color="C1", lw=0.6)
        ax[i, 1].set(xlim=(0, 25), ylim=(1e-5, 2))
        ax[i, 2].plot(ms(t[idx]), x[idx], "k--", lw=1, label="original")
        ax[i, 2].plot(ms(t[idx]), x_env[idx], color="C3", lw=1,
                      label=f"recuperada (ρ={m_env['correlacion']:.3f})")
        ax[i, 2].legend(fontsize=7, loc="upper right")
    ax[0, 0].set_title("Señal recibida (tiempo)")
    ax[0, 1].set_title("Espectro recibido (escala log)")
    ax[0, 2].set_title("Mensaje demodulado (envolvente)")
    for j, lab in enumerate(["Tiempo [ms]", "Frecuencia [kHz]", "Tiempo [ms]"]):
        ax[-1, j].set_xlabel(lab)
    guardar(fig, "05_efecto_ruido.png")
    return filas


def curva_snr(t, x, s):
    """Barrido de SNR de entrada vs. SNR de salida para ambos detectores."""
    snrs = np.arange(-5, 31, 1)
    env, coh = [], []
    for snr in snrs:
        r = agregar_ruido(s, snr)
        env.append(metricas(x, demodular_envolvente(r))["snr_salida_db"])
        coh.append(metricas(x, demodular_coherente(r, t))["snr_salida_db"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(snrs, env, "o-", ms=3, label="Detector de envolvente")
    ax.plot(snrs, coh, "s-", ms=3, label="Detector coherente")
    ax.set(title="Desempeño frente al ruido: SNR de entrada vs. salida",
           xlabel="SNR en el canal [dB]", ylabel="SNR del mensaje recuperado [dB]")
    ax.axvspan(-5, 5, color="red", alpha=0.07)
    ax.text(-4.5, max(coh) - 3, "Baja SNR: la envolvente\nrinde menos que el coherente", color="C3", fontsize=9)
    ax.legend()
    guardar(fig, "06_curva_snr.png")


def graficar_atenuacion(t, x, s, atenuaciones):
    """Misma potencia de ruido en el receptor; la señal se atenúa."""
    idx = ventana(t)
    p_ruido = np.mean(s ** 2) / 10 ** (30 / 10)   # SNR = 30 dB sin pérdida
    fig, ax = plt.subplots(len(atenuaciones), 2, figsize=(11, 2.4 * len(atenuaciones)))
    filas = []
    for i, att in enumerate(atenuaciones):
        r, alfa = canal_con_atenuacion(s, att, p_ruido)
        # El receptor compensa la ganancia (control automático de ganancia, AGC)
        r_agc = r / alfa
        x_rec = demodular_envolvente(r_agc)
        m_env = metricas(x, x_rec)
        m_coh = metricas(x, demodular_coherente(r_agc, t))
        filas.append(("atenuacion", f"{att} dB", m_env, m_coh))
        ax[i, 0].plot(ms(t[idx]), r[idx], color="C1", lw=0.6)
        ax[i, 0].set(ylabel=f"-{att} dB", ylim=(-1.9, 1.9))
        ax[i, 1].plot(ms(t[idx]), x[idx], "k--", lw=1)
        ax[i, 1].plot(ms(t[idx]), x_rec[idx], color="C3", lw=1)
        ax[i, 1].set_title(f"SNR efectiva ≈ {30 - att} dB, "
                           f"ρ = {m_env['correlacion']:.3f}", fontsize=9)
    ax[0, 0].set_title("Señal recibida (sin AGC)")
    ax[-1, 0].set_xlabel("Tiempo [ms]")
    ax[-1, 1].set_xlabel("Tiempo [ms]")
    guardar(fig, "07_efecto_atenuacion.png")
    return filas


def graficar_distorsion(t, x, s):
    idx = ventana(t)
    casos = {
        "Lineal (referencia)": dict(),
        "No lineal cuadrática (a2=0.3)": dict(a2=0.3),
        "No lineal cúbica (a3=-0.25)": dict(a3=-0.25),
        "Saturación (recorte en ±1.1)": dict(recorte=1.1),
    }
    fig, ax = plt.subplots(len(casos), 3, figsize=(13, 2.5 * len(casos)))
    filas = []
    for i, (nombre, p) in enumerate(casos.items()):
        y = amplificador_no_lineal(s, **p)
        x_env = demodular_envolvente(y)
        m_env = metricas(x, x_env)
        m_coh = metricas(x, demodular_coherente(y, t))
        filas.append(("distorsion", nombre, m_env, m_coh))
        ax[i, 0].plot(ms(t[idx]), y[idx], color="C1", lw=0.6)
        ax[i, 0].set_ylabel(nombre, fontsize=8)
        f, Y = espectro(y)
        ax[i, 1].semilogy(f / 1e3, Y + 1e-6, color="C1", lw=0.7)
        ax[i, 1].set(xlim=(0, 35), ylim=(1e-5, 2))
        ax[i, 2].plot(ms(t[idx]), x[idx], "k--", lw=1)
        ax[i, 2].plot(ms(t[idx]), x_env[idx], color="C3", lw=1)
        ax[i, 2].set_title(f"ρ = {m_env['correlacion']:.3f}, "
                           f"NMSE = {m_env['nmse_db']:.1f} dB", fontsize=9)
    ax[0, 0].set_title("Salida del amplificador")
    ax[0, 1].set_title("Espectro (armónicos en 2fc, 3fc)")
    ax[-1, 0].set_xlabel("Tiempo [ms]")
    ax[-1, 1].set_xlabel("Frecuencia [kHz]")
    ax[-1, 2].set_xlabel("Tiempo [ms]")
    guardar(fig, "08_distorsion_no_lineal.png")
    return filas


def graficar_sobremodulacion(t, x):
    idx = ventana(t)
    indices = [0.5, 1.0, 1.5]
    fig, ax = plt.subplots(len(indices), 2, figsize=(11, 2.6 * len(indices)))
    filas = []
    for i, m in enumerate(indices):
        s_m = modular_am(x, t, m=m)
        x_env = demodular_envolvente(s_m, m=m)
        x_coh = demodular_coherente(s_m, t, m=m)
        m_env, m_coh = metricas(x, x_env), metricas(x, x_coh)
        filas.append(("sobremodulacion", f"m={m}", m_env, m_coh))
        ax[i, 0].plot(ms(t[idx]), s_m[idx], color="C1", lw=0.6)
        ax[i, 0].plot(ms(t[idx]), 1 + m * x[idx], "k--", lw=1)
        ax[i, 0].set_ylabel(f"m = {m}")
        ax[i, 1].plot(ms(t[idx]), x[idx], "k--", lw=1, label="original")
        ax[i, 1].plot(ms(t[idx]), x_env[idx], color="C3", lw=1, label="envolvente")
        ax[i, 1].plot(ms(t[idx]), x_coh[idx], color="C0", lw=1, ls=":", label="coherente")
        ax[i, 1].set_title(f"ρ envolvente = {m_env['correlacion']:.3f} | "
                           f"ρ coherente = {m_coh['correlacion']:.3f}", fontsize=9)
    ax[0, 1].legend(fontsize=7, loc="upper right")
    ax[0, 0].set_title("Señal AM y envolvente ideal 1 + m·x(t)")
    ax[-1, 0].set_xlabel("Tiempo [ms]")
    ax[-1, 1].set_xlabel("Tiempo [ms]")
    guardar(fig, "09_sobremodulacion.png")
    return filas


def guardar_resultados(filas, ruta="resultados.csv"):
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["escenario", "caso", "rho_envolvente", "nmse_envolvente_db",
                    "rho_coherente", "nmse_coherente_db"])
        for esc, caso, me, mc in filas:
            w.writerow([esc, caso, f"{me['correlacion']:.4f}", f"{me['nmse_db']:.2f}",
                        f"{mc['correlacion']:.4f}", f"{mc['nmse_db']:.2f}"])
    print(f"  [tabla]  {ruta}")
    print("\n{:<16} {:<32} {:>8} {:>9} {:>8} {:>9}".format(
        "Escenario", "Caso", "ρ env", "NMSE env", "ρ coh", "NMSE coh"))
    for esc, caso, me, mc in filas:
        print("{:<16} {:<32} {:>8.4f} {:>9.2f} {:>8.4f} {:>9.2f}".format(
            esc, caso, me["correlacion"], me["nmse_db"],
            mc["correlacion"], mc["nmse_db"]))


# ===========================================================================
# PROGRAMA PRINCIPAL
# ===========================================================================
def main(mostrar=False):
    configurar_estilo()
    print("Simulación AM: fs = %d Hz, fc = %d Hz, m = %.2f" % (FS, FC, M_INDEX))

    # 1. Señal de entrada
    x = generar_mensaje(t)
    graficar_mensaje(t, x)

    # 2. Modulación
    c = portadora(t)
    s = modular_am(x, t)
    s_sc = modular_dsb_sc(x, t)

    # 3. Visualización tiempo / frecuencia
    graficar_modulacion(t, x, c, s, s_sc)
    graficar_espectro_am(s)

    # Eficiencia de potencia de la AM: η = m²·<x²> / (1 + m²·<x²>)
    px = np.mean(x ** 2)
    eta = M_INDEX ** 2 * px / (1 + M_INDEX ** 2 * px)
    print(f"  Eficiencia de potencia (potencia en bandas laterales): {eta*100:.1f} %")
    print(f"  Ancho de banda AM = 2·fmax = {2*F2} Hz")

    # 4-6. Escenarios del canal
    filas = [("referencia", "sin canal", metricas(x, demodular_envolvente(s)),
              metricas(x, demodular_coherente(s, t)))]
    filas += graficar_ruido(t, x, s, [30, 15, 5, 0])
    curva_snr(t, x, s)
    filas += graficar_atenuacion(t, x, s, [0, 10, 20, 30])
    filas += graficar_distorsion(t, x, s)
    filas += graficar_sobremodulacion(t, x)

    guardar_resultados(filas)
    if mostrar:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulación de modulación AM")
    parser.add_argument("--mostrar", action="store_true",
                        help="abrir las ventanas de las gráficas")
    args = parser.parse_args()
    if not args.mostrar:
        matplotlib.use("Agg")          # Backend sin ventanas (servidores / CI)
    import matplotlib.pyplot as plt    # noqa: E402  (después de elegir backend)
    main(mostrar=args.mostrar)
