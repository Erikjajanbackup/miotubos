"""Combinar familias complementarias y medir qué omisiones cambian."""

import csv

import ampliacion_miotubos as amp
import calibracion_miotubos as cal
import cv2
import numpy as np

ronda, base, previo = cal.ronda, cal.base, cal.previo
SALIDA = ronda.SALIDA
VISTAS = ("d4", "escalas", "contraste")


def elegir():
    tta = base.leer(SALIDA / "tta.json")
    fin = base.leer(SALIDA / "reentrenado.json")["resultados"]
    r = tta["resultados"]
    # Una receta representativa por familia, seleccionada sólo para desarrollo.
    redes = sorted(amp.MODELOS, key=lambda k: r[k]["en_50"]["ap"], reverse=True)[:4]
    red, vista = max(((k, j) for k in tta["modelos_tta"] for j in VISTAS),
                     key=lambda x: r[f"{x[0]}_{x[1]}"]["en_50"]["ap"])
    modo = max(("continuo", "errores"), key=lambda k: fin[f"pareja_{k}"]["en_50"]["ap"])
    return dict(piramides=redes, red_tta=red, vista=vista, reentrenado=modo)


def mapas(n, carpeta, receta):
    ref = cal.mapas_ref(carpeta, n)[cal.REFERENCIA]
    piramides = amp.media([amp.leer_modelo(n, k) for k in receta["piramides"]])
    carpeta_tta = SALIDA / f"mapas_tta_{receta['red_tta']}"
    fresco = np.load(carpeta_tta / f"{cal.clave(n)}.npy", allow_pickle=False, mmap_mode="r")
    vista = fresco[VISTAS.index(receta["vista"])]
    ajustado = np.load(SALIDA / "mapas_reentrenados" / f"{cal.clave(n)}.npy",
                       allow_pickle=False, mmap_mode="r")
    ajuste = ajustado[int(receta["reentrenado"] == "errores")]
    familias = amp.media([piramides, vista, ajuste])
    ref_log = cal.puntaje_logit(ref)
    nuevo_log = sum(cal.puntaje_logit(z) for z in (piramides, vista, ajuste))/3
    log_pool = .40*ref_log + .60*nuevo_log
    # Conservar el consenso sin asignar igual peso a una señal aislada.
    consenso = np.maximum(np.minimum(piramides, vista),
                          np.minimum(np.maximum(piramides, vista), ajuste))
    return {cal.REFERENCIA: ref,
            "fusion_piramides": piramides,
            "fusion_tres_familias": familias,
            "fusion_ref_25": cal.mezclar(familias, ref, .25),
            "fusion_ref_40": cal.mezclar(familias, ref, .40),
            "fusion_ref_60": cal.mezclar(familias, ref, .60),
            "fusion_ref_logits": cal.bins_logit(log_pool),
            "fusion_ref_mediana": cal.mezclar(ref, consenso, .55)}


def calcular():
    receta = elegir()
    registro = SALIDA / "familias_fusion.json"
    if registro.exists() and base.leer(registro) != receta:
        raise ValueError("Cambiaron las familias elegidas para la fusión")
    base.guardar(registro, receta)
    for i, _, val, _ in ronda.cohortes():
        destino = SALIDA / f"pliegue{i}_fusion.npz"
        if destino.exists():
            continue
        carpeta = SALIDA / "mapas_referencia" / f"pliegue{i}"
        h = cal.plegar(val, lambda n, im: mapas(n, carpeta, receta), cal.obtener_muestras(i), "fusion")
        previo.guardar_npz(destino, nombres=np.array(val), **h)
    datos = cal.cargar_hist_patron("pliegue{i}_fusion.npz")
    resumen = cal.resumir(datos)
    base.guardar(SALIDA / "fusion.json", resumen)
    return receta, resumen


def auditar(receta, resumen):
    resultados = resumen["resultados"]
    ganador = max((k for k in resultados if k != cal.REFERENCIA),
                   key=lambda k: resultados[k]["en_50"]["precision"])
    corte_ref = round(256*resultados[cal.REFERENCIA]["en_50"]["umbral"])
    corte_nuevo = round(256*resultados[ganador]["en_50"]["umbral"])
    filas = []
    for i, _, val, meta in ronda.cohortes():
        carpeta = SALIDA / "mapas_referencia" / f"pliegue{i}"
        for j, (n, (im, real)) in enumerate(previo.cargar_imagenes(val), 1):
            pred = mapas(n, carpeta, receta)
            anterior = pred[cal.REFERENCIA]>=corte_ref
            nuevo = pred[ganador]>=corte_nuevo
            comp_ref = base.objetos(anterior, real)
            comp_nuevo = base.objetos(nuevo, real)
            real = real!=0
            acierto = anterior & real
            omitido = ~anterior & real
            distancia = cv2.distanceTransform((~anterior).astype(np.uint8), cv2.DIST_L2, 5)
            lejos = omitido & (distancia>16)
            sub = base.remuestrear(im,.125,cv2.INTER_AREA).astype(np.float32)
            fondo = cv2.resize(cv2.GaussianBlur(sub,(0,0),6),im.shape[::-1],interpolation=cv2.INTER_LINEAR)
            contraste_bajo = (np.abs(im-fondo)<10)&real
            distancia_borde = cv2.distanceTransform(real.astype(np.uint8),cv2.DIST_L2,5)
            cerca_borde = (distancia_borde>0)&(distancia_borde<=2)
            h = dict(imagen=n, pozo=meta[n]["pozo"], pliegue=i,
                     area_real=int(real.sum()), omitidos_referencia=int(omitido.sum()),
                     recuperados=int((nuevo & omitido).sum()), perdidos=int((~nuevo & acierto).sum()),
                     omitidos_lejos=int(lejos.sum()), recuperados_lejos=int((nuevo & lejos).sum()),
                     fp_referencia=int((anterior & ~real).sum()), fp_nuevo=int((nuevo & ~real).sum()))
            for etiqueta, region in (("contraste_bajo",contraste_bajo),("borde_2px",cerca_borde)):
                h[f"{etiqueta}_positivos"] = int(region.sum())
                h[f"{etiqueta}_tp_ref"] = int((anterior&region).sum())
                h[f"{etiqueta}_tp_nuevo"] = int((nuevo&region).sum())
            for prefijo, componentes in (("obj_ref",comp_ref),("obj_nuevo",comp_nuevo)):
                for tipo, cantidad in zip(("tp","fp","fn"),componentes):
                    h[f"{prefijo}_{tipo}"] = int(cantidad)
            filas.append(h)
            if j % 30 == 0 or j == len(val):
                print("auditoría de fusión", i, j, "/", len(val), flush=True)
    campos = tuple(filas[0])
    with (SALIDA / "auditoria_fusion.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(filas)
    sumas = {k:sum(r[k] for r in filas) for k in campos[3:]}
    objetos = {}
    for k in ("obj_ref","obj_nuevo"):
        tp,fp,fn = (sumas[f"{k}_{m}"] for m in ("tp","fp","fn"))
        objetos[k] = dict(precision=tp/max(tp+fp,1),sensibilidad=tp/max(tp+fn,1),tp=tp,fp=fp,fn=fn)
    base.guardar(SALIDA/"auditoria_fusion.json",
                 dict(ganador=ganador, umbral_referencia=corte_ref, umbral_nuevo=corte_nuevo,
                      imagenes=len(filas), sumas=sumas, componentes_iou50=objetos))


if __name__ == "__main__":
    receta, resumen = calcular()
    auditar(receta, resumen)
