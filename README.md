# Sistema de Modulación en Amplitud (AM) en Python

**Autor:** Salvador Muñoz Hernandez
**Materia:** Señales y Sistemas

Simulación de un sistema de comunicación **AM de doble banda lateral con portadora**
(AM-DSB-FC) y análisis de su desempeño frente a **ruido**, **atenuación** y
**distorsión**, en el dominio del tiempo y de la frecuencia.

## Objetivo

1. Generar una señal de información de baja frecuencia.
2. Modularla en amplitud multiplicándola por una portadora de alta frecuencia.
3. Visualizar la señal modulada en tiempo y frecuencia.
4. Pasarla por distintos canales (ruido, atenuación, distorsión no lineal,
   sobremodulación) y medir qué tan bien se recupera el mensaje.

## Modelo

| Elemento | Expresión | Valor usado |
|---|---|---|
| Mensaje | `x(t) = 0.6·cos(2π·500t) + 0.4·sin(2π·1200t)` (normalizado a ±1) | f_max = 1.2 kHz |
| Portadora | `c(t) = Ac·cos(2π·fc·t)` | Ac = 1, fc = 10 kHz |
| Señal AM | `s(t) = Ac·[1 + m·x(t)]·cos(2π·fc·t)` | m = 0.7 |
| Muestreo | — | fs = 200 kHz, 50 ms |

**Receptores implementados**

- *Detector de envolvente*: `|hilbert(s)|` → filtro pasa-bajas → quitar DC.
- *Detector coherente*: `s(t)·cos(2π·fc·t)` → filtro pasa-bajas → quitar DC.

**Métricas**: coeficiente de correlación ρ entre el mensaje original y el
recuperado, y error cuadrático medio normalizado (NMSE, en dB).

## Estructura del código (`modulacion_am.py`)

1. **Definición de la señal de entrada** – `generar_mensaje()`
2. **Implementación de la modulación** – `portadora()`, `modular_am()`, `modular_dsb_sc()`
3. **Demodulación** – `demodular_envolvente()`, `demodular_coherente()`
4. **Canal** – `agregar_ruido()`, `canal_con_atenuacion()`, `amplificador_no_lineal()`
5. **Métricas** – `metricas()`, `espectro()`
6. **Visualización** – una función `graficar_*()` por escenario

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
python modulacion_am.py            # guarda las figuras en figuras/ y la tabla en resultados.csv
python modulacion_am.py --mostrar  # además abre las ventanas de matplotlib
```

## Resultados

| Figura | Qué muestra |
|---|---|
| `01_mensaje.png` | Señal de entrada antes de modular y su espectro (500 Hz y 1.2 kHz) |
| `02_modulacion_tiempo.png` | Mensaje, portadora y señal AM con su envolvente |
| `03_am_vs_dsbsc.png` | AM con portadora vs. producto directo x·c (DSB-SC) |
| `04_modulacion_frecuencia.png` | Portadora en 10 kHz + bandas laterales en 10 ± 0.5 y 10 ± 1.2 kHz |
| `05_efecto_ruido.png` | Señal, espectro y mensaje recuperado con SNR = 30, 15, 5 y 0 dB |
| `06_curva_snr.png` | SNR de entrada vs. SNR del mensaje recuperado (ambos detectores) |
| `07_efecto_atenuacion.png` | Atenuación de 0 a 30 dB con ruido fijo en el receptor |
| `08_distorsion_no_lineal.png` | Amplificador cuadrático, cúbico y con saturación |
| `09_sobremodulacion.png` | m = 0.5, 1.0 y 1.5 |

![Señal AM](figuras/02_modulacion_tiempo.png)
![Espectro AM](figuras/04_modulacion_frecuencia.png)

### Métricas obtenidas (`resultados.csv`)

| Escenario | Caso | ρ envolvente | NMSE env. [dB] | ρ coherente | NMSE coh. [dB] |
|---|---|---|---|---|---|
| Ruido | SNR = 30 dB | 0.9999 | −35.9 | 0.9999 | −35.8 |
| Ruido | SNR = 15 dB | 0.9957 | −20.6 | 0.9959 | −20.8 |
| Ruido | SNR = 5 dB | 0.9558 | −10.5 | 0.9588 | −10.5 |
| Ruido | SNR = 0 dB | 0.8460 | −5.2 | 0.8996 | −6.5 |
| Atenuación | 10 dB | 0.9988 | −26.3 | 0.9988 | −26.3 |
| Atenuación | 20 dB | 0.9876 | −16.1 | 0.9886 | −16.3 |
| Atenuación | 30 dB | 0.8321 | −5.0 | 0.8932 | −6.1 |
| Distorsión | Cuadrática (a2 = 0.3) | 1.0000 | −40.3 | 1.0000 | −44.4 |
| Distorsión | Cúbica (a3 = −0.25) | 0.8902 | −4.0 | 0.8739 | −3.7 |
| Distorsión | Saturación (±1.1) | 0.9751 | −10.9 | 0.9738 | −10.7 |
| Sobremodulación | m = 1.0 | 1.0000 | −63.9 | 1.0000 | −53.0 |
| Sobremodulación | m = 1.5 | 0.9764 | −12.6 | 1.0000 | −55.7 |

## Hallazgos principales

- **Espectro**: la multiplicación por la portadora traslada el mensaje a ±fc.
  La AM ocupa un ancho de banda de **2·f_max = 2.4 kHz**.
- **Eficiencia**: con m = 0.7 solo el **11.4 %** de la potencia va en las
  bandas laterales (la información); el resto se gasta en la portadora.
- **Ruido**: la SNR del mensaje recuperado sigue casi 1:1 a la del canal.
  Por debajo de ~5 dB el detector de envolvente rinde peor que el coherente.
- **Atenuación**: con ruido fijo en el receptor, cada dB de pérdida es un dB
  menos de SNR. El control de ganancia (AGC) recupera el nivel, pero no la SNR.
- **Distorsión no lineal**: los términos pares (x²) generan componentes en DC y
  2fc que el filtro elimina; los impares (x³) y la saturación crean
  intermodulación **dentro de la banda** y deforman el mensaje.
- **Sobremodulación** (m > 1): la envolvente cruza cero y el detector de
  envolvente recorta los valles; el detector coherente todavía recupera el
  mensaje, a cambio de necesitar una portadora local sincronizada.

## Requisitos

- Python 3.9 o superior
- NumPy, SciPy, Matplotlib
