"""Medir el promedio de tres inicializaciones de la pirámide mejor situada."""

import argparse
from datetime import datetime, timezone

import ampliacion_miotubos as amp
import calibracion_miotubos as cal
import fusion_miotubos as fus
import numpy as np

ronda, base, previo = cal.ronda, cal.base, cal.previo
SALIDA = ronda.SALIDA


def tiempo(hasta):
    return (hasta - datetime.now(timezone.utc)).total_seconds() if hasta else float("inf")


def variantes(n, im, k, red, receta, fusion_key, carpeta):
    original = amp.leer_modelo(n,k)
    escala = ronda.VARIANTES[k][1]
    preds = [amp.seguro(p,im,escala) for p in red]
    semillas = amp.media([original,*preds])
    ref = cal.mapas_ref(carpeta,n)[cal.REFERENCIA]
    otra = fus.mapas(n,carpeta,receta)[fusion_key]
    return {
        "semillas_piramide": semillas,
        "ref_semillas_45": cal.mezclar(ref,semillas,.45),
        "ref_semillas_65": cal.mezclar(ref,semillas,.65),
        "fusion_semillas_25": cal.mezclar(otra,semillas,.25),
        "fusion_semillas_45": cal.mezclar(otra,semillas,.45),
    }


def ejecutar(limite):
    k = amp.catalogo("ampliado.json")[0]
    receta = base.leer(SALIDA/"familias_fusion.json")
    mezcla = base.leer(SALIDA/"fusion.json")["resultados"]
    fusion_key = max((p for p in mezcla if p != cal.REFERENCIA),key=lambda p:mezcla[p]["en_50"]["ap"])
    definicion = dict(piramide=k, fusion=fusion_key, semillas=[9200,10200])
    ruta_decision = SALIDA/"semillas_decision.json"
    if ruta_decision.exists() and base.leer(ruta_decision) != definicion:
        raise ValueError("Cambió la receta de semillas")
    base.guardar(ruta_decision,definicion)
    terminado = []
    for i,train,val,_ in ronda.cohortes():
        hist = SALIDA/f"pliegue{i}_semillas.npz"
        if hist.exists():
            terminado.append(i)
            continue
        if tiempo(limite)<12*60:
            break
        modelos = []
        for s in definicion["semillas"]:
            ruta = SALIDA/f"pliegue{i}_{k}_semilla{s}.pt"
            ronda.entrenar(k,train,ruta,s+i)
            modelos.append(ronda.restaurar(k,ruta))
        carpeta = SALIDA/"mapas_referencia"/f"pliegue{i}"
        h = cal.plegar(val,lambda n,im:variantes(n,im,k,modelos,receta,fusion_key,carpeta),
                       cal.obtener_muestras(i),"semillas")
        previo.guardar_npz(hist,nombres=np.array(val),**h)
        del modelos
        ronda.torch.cuda.empty_cache()
        terminado.append(i)
        base.guardar(SALIDA/"semillas_progreso.json",dict(pliegues=terminado,receta=definicion))
    if len(terminado)==3:
        h = cal.cargar_hist_patron("pliegue{i}_mezclas.npz")
        h.update(cal.cargar_hist_patron("pliegue{i}_semillas.npz"))
        resumen = cal.resumir(h)
        resumen["receta_semillas"] = definicion
        base.guardar(SALIDA/"semillas.json",resumen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hasta", help="Hora límite UTC en formato ISO 8601.")
    args = parser.parse_args()
    ejecutar(datetime.fromisoformat(args.hasta) if args.hasta else None)
