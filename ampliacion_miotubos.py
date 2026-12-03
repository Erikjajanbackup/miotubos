"""Pruebas de escala, rotación y mezclas con modelos de geometría y muestreo equilibrado."""

import argparse

import calibracion_miotubos as cal
import cv2
import numpy as np

ronda, previo, base = cal.ronda, cal.previo, cal.base
SALIDA = ronda.SALIDA
EXTENSION = (*ronda.GEOMETRIA, *ronda.EQUILIBRADOS, "swin_fpn")
MODELOS = (*ronda.INICIALES, *EXTENSION)


def leer_modelo(nombre, variante):
    return cal.leer_png(SALIDA / f"mapas_{variante}" / f"{cal.clave(nombre)}.png")


def media(m):
    suma = np.zeros(m[0].shape, np.uint16)
    for a in m:
        suma += a
    return ((suma + len(m)//2) // len(m)).astype(np.uint8)


def evaluar_nuevos():
    for i, _, val, _ in ronda.cohortes():
        destino = SALIDA / f"pliegue{i}_ampliado.npz"
        if destino.exists():
            continue
        carpeta = SALIDA / "mapas_referencia" / f"pliegue{i}"

        def obtener(n, _):
            ref = cal.mapas_ref(carpeta, n)[cal.REFERENCIA]
            mapas = {k: leer_modelo(n, k) for k in MODELOS}
            salidas = {k: m for k, m in mapas.items() if k in EXTENSION}
            for k, m in salidas.copy().items():
                for peso in (.25, .45):
                    salidas[f"ref_{k}_{round(100*peso)}"] = cal.mezclar(ref, m, peso)
            geo = media([mapas[k] for k in ronda.GEOMETRIA])
            equilibrado = media([mapas[k] for k in ronda.EQUILIBRADOS])
            completo = media(list(mapas.values()))
            salidas.update(ref_geometria_40=cal.mezclar(ref, geo, .40),
                           ref_equilibrados_40=cal.mezclar(ref, equilibrado, .40))
            for peso in (.40, .60, .80):
                salidas[f"ref_colectivo_{round(100*peso)}"] = cal.mezclar(ref, completo, peso)
            paso = .60*cal.puntaje_logit(ref) + .40*cal.puntaje_logit(completo)
            salidas["ref_colectivo_logits"] = cal.bins_logit(paso)
            return salidas

        h = cal.plegar(val, obtener, cal.obtener_muestras(i), "ampliado")
        previo.guardar_npz(destino, nombres=np.array(val), **h)
    hist = cal.cargar_hist_patron("pliegue{i}_mezclas.npz")
    hist.update(cal.cargar_hist_patron("pliegue{i}_ampliado.npz"))
    base.guardar(SALIDA / "ampliado.json", cal.resumir(hist))


def seguro(modelo, im, escala):
    try:
        return ronda.prediccion(modelo, im, escala, True)
    except ronda.torch.OutOfMemoryError:
        ronda.torch.cuda.empty_cache()
    # Alineación y contexto fijo a ambos lados de cada franja en equipos con menor VRAM.
    salida = np.empty(im.shape, np.uint8)
    for inicio in range(0, len(im), 480):
        fin = min(inicio+480, len(im))
        izq, der = max(0, inicio-192), min(len(im), fin+192)
        salida[inicio:fin] = ronda.prediccion(modelo, im[izq:der], escala, True)[inicio-izq:fin-izq]
    return salida


def catalogo(nombre):
    resultados = base.leer(SALIDA / nombre)["resultados"]
    # Criterio prefijado para continuar explorando. Este ranking usa desarrollo.
    return sorted(MODELOS, key=lambda k: resultados[k]["en_50"]["ap"], reverse=True)


def fase_tta():
    seleccion = catalogo("ampliado.json")[:2]
    for k in seleccion:
        for i, _, val, _ in ronda.cohortes():
            ruta = SALIDA / f"pliegue{i}_{k}_tta.npz"
            if ruta.exists():
                continue
            mapa_base = SALIDA / "mapas_referencia" / f"pliegue{i}"
            modelo = ronda.restaurar(k, SALIDA / f"pliegue{i}_{k}.pt")
            escala = ronda.VARIANTES[k][1]
            clahe = cv2.createCLAHE(clipLimit=1.25, tileGridSize=(8, 8))
            muestras = cal.obtener_muestras(i)
            datos = {}
            for j, (n, (im, real)) in enumerate(previo.cargar_imagenes(val), 1):
                ref = cal.mapas_ref(mapa_base, n)[cal.REFERENCIA]
                normal = leer_modelo(n, k)
                cache = SALIDA / f"mapas_tta_{k}" / f"{cal.clave(n)}.npy"
                if cache.exists():
                    rotada, multi, foto = np.load(cache, allow_pickle=False, mmap_mode="r")
                else:
                    rotaciones = [normal]
                    for angulo in (1, 2, 3):
                        orientada = np.rot90(im, angulo).copy()
                        rotaciones.append(np.rot90(seguro(modelo, orientada, escala), -angulo))
                    rotada = media(rotaciones)
                    menor = seguro(modelo, im, max(.30, .78*escala))
                    mayor = seguro(modelo, im, min(.80, 1.20*escala))
                    multi = media([menor, normal, mayor])
                    contrastada = cv2.addWeighted(im, .65, clahe.apply(im), .35, 0)
                    foto = seguro(modelo, contrastada, escala)
                    cal.empaquetar(cache, (rotada, multi, foto))
                opciones = {
                    f"{k}_d4": rotada,
                    f"{k}_escalas": multi,
                    f"{k}_contraste": foto,
                    f"ref_{k}_d4": cal.mezclar(ref, rotada, .40),
                    f"ref_{k}_escalas": cal.mezclar(ref, multi, .40),
                    f"ref_{k}_contraste": cal.mezclar(ref, cal.mezclar(normal, foto, .5), .40),
                    f"ref_{k}_tta": cal.mezclar(ref, media([rotada, multi, normal, foto]), .45),
                }
                for etiqueta, idx in opciones.items():
                    datos.setdefault(etiqueta, []).append(base.conteos_pixeles(idx, real))
                if n in muestras:
                    cal.guardar_muestra(f"tta_{k}", muestras[n], opciones)
                if j % 15 == 0 or j == len(val):
                    print("TTA", i, k, j, "/", len(val), flush=True)
            previo.guardar_npz(ruta, nombres=np.array(val), **{p: np.stack(h) for p, h in datos.items()})
            del modelo
            ronda.torch.cuda.empty_cache()
    hist = cal.cargar_hist_patron("pliegue{i}_mezclas.npz")
    hist.update(cal.cargar_hist_patron("pliegue{i}_ampliado.npz"))
    for k in seleccion:
        hist.update(cal.cargar_hist_patron("pliegue{i}_" + k + "_tta.npz"))
    resumen = cal.resumir(hist)
    resumen["modelos_tta"] = seleccion
    base.guardar(SALIDA / "tta.json", resumen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fase", choices=("ampliado", "tta"))
    opciones = parser.parse_args()
    if opciones.fase == "ampliado":
        evaluar_nuevos()
    else:
        fase_tta()
