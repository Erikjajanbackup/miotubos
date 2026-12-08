"""Línea base de segmentación por píxel, ejecutable en CPU."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


RAIZ = Path(__file__).resolve().parent
# Los mismos pozos retenidos que en experimento_placas.py.
PLIEGUES = (("A2",), ("A3", "B3", "B1"), ("A1", "B2"))
SEMILLA = 42
MUESTRAS = 1536
BINS = 256


def leer_par(datos, nombre):
    with Image.open(datos / "images" / nombre) as original:
        gris = np.array(original.convert("L"))
    with Image.open(datos / "masks_png" / nombre) as archivo:
        pixeles = np.array(archivo.convert("L"))
    if gris.shape != pixeles.shape:
        raise ValueError(f"Dimensiones distintas entre imagen y máscara: {nombre}")
    return gris, pixeles > 0


def caracteristicas(gris):
    alto, ancho = gris.shape
    intensidad = cv2.resize(gris, (ancho // 4, alto // 4), interpolation=cv2.INTER_AREA)
    intensidad = intensidad.astype(np.float32) / 255
    media = cv2.GaussianBlur(intensidad, (0, 0), 2)
    fondo = cv2.GaussianBlur(intensidad, (0, 0), 8)
    gradiente = cv2.magnitude(cv2.Sobel(media, -1, 1, 0), cv2.Sobel(media, -1, 0, 1))
    return np.stack((intensidad, intensidad - media, media - fondo, gradiente), axis=-1)


def muestrear(x, mascara, rng):
    alto, ancho, canales = x.shape
    y = cv2.resize(mascara.astype(np.uint8), (ancho, alto), interpolation=cv2.INTER_NEAREST_EXACT)
    indices = rng.choice(y.size, min(MUESTRAS, y.size), replace=False)
    return x.reshape(-1, canales)[indices], y.ravel()[indices]


def ajustar(nombres, muestras):
    x, y = zip(*(muestras[n] for n in nombres))
    modelo = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=300),
    )
    return modelo.fit(np.concatenate(x), np.concatenate(y))


def histograma(x, mascara, modelo):
    # Incorporar el escalado a la ecuación logística para operar sobre mapas.
    escala, logistica = modelo.steps[0][1], modelo.steps[1][1]
    coef = (logistica.coef_[0] / escala.scale_).astype(np.float32)
    sesgo = logistica.intercept_[0] - coef @ escala.mean_
    logits = cv2.transform(x, coef[None, :]) + sesgo
    alto, ancho = mascara.shape
    prob = cv2.resize(expit(logits), (ancho, alto), interpolation=cv2.INTER_LINEAR)
    indices = np.clip((prob * BINS).astype(np.int32), 0, BINS - 1)
    positivos = np.bincount(indices[mascara], minlength=BINS)
    totales = np.bincount(indices.ravel(), minlength=BINS)
    return np.stack((positivos, totales - positivos))


def curva(hist):
    tp, fp = np.cumsum(hist[:, ::-1], axis=1)[:, ::-1]
    precision = tp / np.maximum(tp + fp, 1)
    sensibilidad = tp / hist[0].sum()
    dice = 2 * tp / np.maximum(tp + fp + hist[0].sum(), 1)
    return precision, sensibilidad, dice


def metricas(hist, corte):
    precision, sensibilidad, dice = curva(hist)
    ap = precision @ (sensibilidad - np.r_[sensibilidad[1:], 0])
    return {
        "umbral": corte / BINS,
        "precision": float(precision[corte]),
        "sensibilidad": float(sensibilidad[corte]),
        "dice": float(dice[corte]),
        "ap": float(ap),
    }


def ejecutar(datos):
    reserva = json.loads((RAIZ / "data/reserva_por_placa.json").read_text(encoding="utf-8"))
    revision = json.loads((RAIZ / "data/mascaras_en_revision.json").read_text(encoding="utf-8"))
    excluidos = set(revision["archivos"])
    desarrollo = {
        fila["archivo"]: fila["pozo"]
        for fila in reserva["desarrollo_elegible_placa_1"]
        if fila["archivo"] not in excluidos
    }
    nombres = sorted(desarrollo)
    prueba = sorted(fila["archivo"] for fila in reserva["prueba_reservada_placa_2"])
    pozos = {pozo for pliegue in PLIEGUES for pozo in pliegue}
    if pozos != set(desarrollo.values()) or desarrollo.keys() & set(prueba):
        raise ValueError("La reserva es incompatible con los pliegues del benchmark.")

    rng = np.random.default_rng(SEMILLA)
    muestras = {}
    for nombre in nombres:
        gris, mascara = leer_par(datos, nombre)
        muestras[nombre] = muestrear(caracteristicas(gris), mascara, rng)

    hist_dev = np.zeros((2, BINS), dtype=np.int64)
    for pozos_val in PLIEGUES:
        train = [n for n in nombres if desarrollo[n] not in pozos_val]
        modelo = ajustar(train, muestras)
        for nombre in (n for n in nombres if desarrollo[n] in pozos_val):
            gris, mascara = leer_par(datos, nombre)
            hist_dev += histograma(caracteristicas(gris), mascara, modelo)

    precision, sensibilidad, _ = curva(hist_dev)
    corte = max(np.flatnonzero(sensibilidad >= 0.50), key=lambda i: (precision[i], i))
    modelo = ajustar(nombres, muestras)
    print(f"Umbral fijado en Placa 1: {corte / BINS:.8f}", flush=True)

    hist_prueba = np.zeros_like(hist_dev)
    for nombre in prueba:
        gris, mascara = leer_par(datos, nombre)
        hist_prueba += histograma(caracteristicas(gris), mascara, modelo)

    return {
        "semilla": SEMILLA,
        "pozos_por_pliegue": PLIEGUES,
        "placa_1_desarrollo": {"imagenes": len(nombres), **metricas(hist_dev, corte)},
        "placa_2_prueba": {"imagenes": len(prueba), **metricas(hist_prueba, corte)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=RAIZ / "vt/vt")
    parser.add_argument("--salida", type=Path, default=RAIZ / "output/benchmark_logistico.json")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    resultados = ejecutar(args.datos)
    contenido = json.dumps(resultados, ensure_ascii=False, indent=2)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(contenido + "\n", encoding="utf-8")
    print(contenido)
