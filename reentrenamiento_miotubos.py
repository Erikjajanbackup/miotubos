"""Continuación de los U-Net existentes con y sin muestreo de errores de ajuste."""

import argparse
import time

import calibracion_miotubos as cal
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ronda, previo, base = cal.ronda, cal.previo, cal.base
SALIDA = ronda.SALIDA
REDES = {"resnet": ("resnet34_unet", .50), "convnext": ("convnext_unet", .68)}
METODOS = ("continuo", "errores")


@torch.inference_mode()
def extraer_anclas(modelo, datos, rng):
    """Elegir anclas según las predicciones en imágenes de ajuste."""
    anclas = []
    for j, (par, _) in enumerate(datos, 1):
        im, real = par
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prob = base.predecir(modelo, im)
        distancia = cv2.dilate(real, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        paso = 6
        p = prob[::paso, ::paso]
        m = real[::paso, ::paso]
        grupos = ((m != 0, ((1-p)**2+.05)), (distancia[::paso, ::paso] == 0, (p**3+.001)))
        categorias = []
        for mascara, score in grupos:
            lugares = np.flatnonzero(mascara)
            if lugares.size:
                peso = score.ravel()[lugares].astype(np.float64)
                muestra = rng.choice(lugares, size=min(180, lugares.size), replace=False, p=peso/peso.sum())
                y, x = np.divmod(muestra, p.shape[1])
                categorias.append(np.stack((y, x), axis=1)*paso)
            else:
                categorias.append(np.empty((0, 2), dtype=np.int32))
        anclas.append(categorias)
        if j % 40 == 0:
            print("anclas de ajuste", j, "/", len(datos), flush=True)
    return anclas


def muestrear(rng, datos, grupos, anclas, lado=384, lote=5):
    x = np.empty((lote, 1, lado, lado), dtype=np.float32)
    y = np.empty_like(x)
    for i in range(lote):
        pozo = grupos[rng.integers(len(grupos))]
        j = rng.choice(pozo[rng.integers(len(pozo))])
        par, positivos = datos[j]
        alto, ancho = par.shape[-2:]
        maximo = np.array((alto-lado, ancho-lado))
        candidato = None
        if anclas is not None and i in (0, 1, 2, 3):
            reserva = anclas[j][int(i == 3)]
            if len(reserva):
                candidato = reserva[rng.integers(len(reserva))]
        if candidato is None and i < 3 and positivos.size:
            cy, cx = divmod(int(rng.choice(positivos)), (ancho+1)//2)
            candidato = 2*np.array((cy, cx))
        if candidato is None:
            arriba, izq = rng.integers(maximo+1)
        else:
            arriba, izq = np.clip(candidato-rng.integers(lado//4, 3*lado//4, size=2), 0, maximo)
        trozo = np.rot90(par[:, arriba:arriba+lado, izq:izq+lado], int(rng.integers(4)), axes=(1, 2))
        if rng.random() < .5:
            trozo = trozo[:, :, ::-1]
        a, b = trozo
        a = base.normalizar(a)*rng.uniform(.80, 1.20)+rng.uniform(-.25, .25)
        if rng.random() < .22:
            a = cv2.GaussianBlur(a, (5, 5), rng.uniform(.45, 1.15))
        x[i, 0], y[i, 0] = a, b
    return torch.as_tensor(x, device=base.DISPOSITIVO), torch.as_tensor(y, device=base.DISPOSITIVO)


def loss(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = logits.sigmoid()
    tp = (p*y).sum()
    tversky = (tp+1)/(tp+.45*(p.sum()-tp)+.55*(y.sum()-tp)+1)
    return .50*bce + .50*(1-tversky)


def entrenar(i, clave, modo, nombres, destino, legado=base.SALIDA):
    arq, escala = REDES[clave]
    if destino.exists():
        ck = torch.load(destino, map_location="cpu", weights_only=True)
        assert ck["firma"] == ronda.firma(nombres) and ck["modo"] == modo
        return
    with cal.carpeta_legacy(legado):
        modelo = previo.base.restaurar(arq, 32, f"pliegue{i}")
    datos = ronda.muestras_ajuste(nombres, escala)
    grupos = ronda.grupos_de_ajuste(nombres)
    rng = np.random.default_rng(7100+i)
    anclas = extraer_anclas(modelo, datos, np.random.default_rng(8100+i)) if modo == "errores" else None
    torch.manual_seed(7100+i)
    modelo.train()
    enc = list(modelo.encoder.parameters())
    ids = {id(p) for p in enc}
    optim = torch.optim.AdamW([{"params": enc, "lr": .000035},
                              {"params": [p for p in modelo.parameters() if id(p) not in ids], "lr": .00016}],
                             weight_decay=.004)
    pasos = 650
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=pasos, eta_min=.000008)
    desde = time.monotonic()
    for j in range(1, pasos+1):
        x, y = muestrear(rng, datos, grupos, anclas)
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = modelo(x.contiguous(memory_format=torch.channels_last)).float()
        costo = loss(logits, y)
        costo.backward()
        nn.utils.clip_grad_norm_(modelo.parameters(), 5)
        optim.step()
        lr.step()
        if j % 100 == 0 or j == pasos:
            print(destino.stem, j, round(costo.item(), 4), round(time.monotonic()-desde), "s", flush=True)
    temporal = destino.with_suffix(".pt.tmp")
    torch.save(dict(estado=modelo.state_dict(), media=base.MEDIA, desv=base.DESV, modo=modo,
                    firma=ronda.firma(nombres), pasos=pasos), temporal)
    temporal.replace(destino)
    del modelo
    torch.cuda.empty_cache()


def restaurar(clave, destino):
    ck = torch.load(destino, map_location="cpu", weights_only=True)
    base.MEDIA, base.DESV = ck["media"], ck["desv"]
    modelo = base.construir_avanzado(REDES[clave][0], preentrenar=False)
    modelo.load_state_dict(ck["estado"])
    return modelo.eval(), base.MEDIA, base.DESV


@torch.inference_mode()
def puntuacion(clave, red, im):
    modelo, base.MEDIA, base.DESV = red
    reduc = base.remuestrear(im, REDES[clave][1], cv2.INTER_AREA)
    return previo.a_bins(base.vista_elegida(modelo, reduc, im.shape, True))


def fase_experimento():
    for i, train, val, _ in ronda.cohortes():
        destino = SALIDA / f"pliegue{i}_reentrenado.npz"
        if destino.exists():
            continue
        rutas = {}
        for k in REDES:
            for modo in METODOS:
                ruta = SALIDA / f"pliegue{i}_{k}_{modo}.pt"
                entrenar(i, k, modo, train, ruta)
                rutas[(k, modo)] = ruta
        carpeta = SALIDA / "mapas_referencia" / f"pliegue{i}"
        redes = {clave: restaurar(clave[0], r) for clave, r in rutas.items()}

        def obtener(n, im):
            ref = cal.mapas_ref(carpeta, n)[cal.REFERENCIA]
            mapas = {(k, m): puntuacion(k, modelo, im) for (k, m), modelo in redes.items()}
            salidas = {f"{k}_{m}": idx for (k, m), idx in mapas.items()}
            for modo in METODOS:
                medio = cal.mezclar(mapas[("resnet", modo)], mapas[("convnext", modo)], .5)
                salidas[f"pareja_{modo}"] = medio
                salidas[f"ref_pareja_{modo}"] = cal.mezclar(ref, medio, .35)
            cal.empaquetar(SALIDA / "mapas_reentrenados" / f"{cal.clave(n)}.npy",
                           [salidas[f"pareja_{m}"] for m in METODOS])
            return salidas

        h = cal.plegar(val, obtener, cal.obtener_muestras(i), "reentrenado")
        previo.guardar_npz(destino, nombres=np.array(val), **h)
        del redes
        torch.cuda.empty_cache()
    hist = cal.cargar_hist_patron("pliegue{i}_mezclas.npz")
    hist.update(cal.cargar_hist_patron("pliegue{i}_reentrenado.npz"))
    base.guardar(SALIDA / "reentrenado.json", cal.resumir(hist))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    fase_experimento()
