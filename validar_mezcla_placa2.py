"""Ajustar en Placa 1 y evaluar un punto de operación fijo en Placa 2."""

from datetime import datetime, timezone
from hashlib import file_digest

import calibracion_miotubos as cal
import numpy as np

ronda, previo, base, torch = cal.ronda, cal.previo, cal.base, cal.torch
ORIGEN = ronda.SALIDA / "mezclas.json"
SALIDA = ronda.SALIDA / "validacion_placa2"
MEZCLA = "ref_convnext_fpn_45"
FPN = "convnext_fpn"
PESO = .45
I = 0
SEMILLA = 45
ETAPAS = (20, 32)


def sha(ruta):
    with ruta.open("rb") as archivo:
        return file_digest(archivo, "sha256").hexdigest()


def ahora():
    return datetime.now(timezone.utc).isoformat()


def fijar(ajuste, prueba):
    desarrollo = base.leer(ORIGEN)
    punto = desarrollo["resultados"][MEZCLA]["con_pisos"]
    protocolo = dict(
        mezcla=MEZCLA, peso_fpn=PESO, peso_referencia=1-PESO,
        pesos_detector_en_referencia=.20, epocas=list(ETAPAS),
        umbral=punto["umbral"], bin_minimo=round(punto["umbral"]*256),
        criterio="Máxima sensibilidad en Placa 1 con los pisos originales de precisión y Dice.",
        piso_precision=desarrollo["piso_precision"], piso_dice=desarrollo["piso_dice"],
        resultado_desarrollo=punto, firma_ajuste=ronda.firma(ajuste), n_ajuste=len(ajuste),
        placas_prueba=sorted({f["placa_id"] for f in prueba}),
        imagenes_prueba=[f["archivo"] for f in prueba],
        sha256_reserva=sha(ronda.MANIFIESTO), sha256_mezclas=sha(ORIGEN),
        placa_2_evaluada_previamente_con_referencia=True,
        semillas=dict(unet=SEMILLA, detector=2126+I, fpn=4200+I),
    )
    ruta = SALIDA / "protocolo.json"
    if ruta.exists():
        previo_protocolo = base.leer(ruta)
        if any(previo_protocolo.get(k) != v for k, v in protocolo.items()):
            raise ValueError("El protocolo de la evaluación ya está fijado.")
        return previo_protocolo
    protocolo["fijado_utc"] = ahora()
    base.guardar(ruta, protocolo)
    print("Protocolo fijado antes de la prueba:", protocolo["bin_minimo"], "/ 256", flush=True)
    return protocolo


def ajustar(ajuste, protocolo):
    carpeta = SALIDA / "legado"
    carpeta.mkdir(exist_ok=True)
    faltan = [arq for arq in base.REDES
              if not all((carpeta/f"pliegue{I}_{arq}_{ep}.pt").exists() for ep in ETAPAS)]
    if faltan:
        nativos, reducidos = base.cargar(ajuste)
        base.normalizacion(ajuste, reducidos)
        with cal.carpeta_legacy(carpeta):
            for arq in faltan:
                base.entrenar(arq, SEMILLA, ajuste, nativos, reducidos, ETAPAS, f"pliegue{I}")
        base.entrenamiento.clear()
        del nativos, reducidos
        torch.cuda.empty_cache()
    detector = SALIDA / "detector.pt"
    if not detector.exists():
        previo.entrenar_detector(I, ajuste, detector)
    fpn = SALIDA / "convnext_fpn.pt"
    ronda.entrenar(FPN, ajuste, fpn, 4200+I)
    archivos = [*(carpeta/f"pliegue{I}_{arq}_{ep}.pt" for arq in base.REDES for ep in ETAPAS), detector, fpn]
    pesos = {a.relative_to(SALIDA).as_posix(): sha(a) for a in archivos}
    ruta = SALIDA / "pesos_fijados.json"
    if ruta.exists():
        if base.leer(ruta)["pesos"] != pesos:
            raise ValueError("Cambiaron los pesos fijados antes de la prueba.")
    else:
        base.guardar(ruta, dict(pesos=pesos, fijados_utc=ahora(),
                               protocolo_sha256=sha(SALIDA/"protocolo.json"), umbral=protocolo["umbral"]))
    return carpeta, detector, fpn


def evaluar(prueba, protocolo, carpeta, detector, fpn):
    nombres = protocolo["imagenes_prueba"]
    mapas = SALIDA / "mapas_referencia"
    cal.referencias(I, nombres, mapas, carpeta, detector)
    modelo = ronda.restaurar(FPN, fpn)
    escala = ronda.VARIANTES[FPN][1]
    cuentas, campos, objetos = [], {}, np.zeros(3, dtype=np.int64)
    metadata = {r["archivo"]: r for r in prueba}
    corte = protocolo["bin_minimo"]
    por_imagen = []
    for n, (imagen, real) in previo.cargar_imagenes(nombres):
        ref = cal.mapas_ref(mapas, n)[cal.REFERENCIA]
        nuevo = ronda.prediccion(modelo, imagen, escala, True)
        idx = cal.mezclar(ref, nuevo, protocolo["peso_fpn"])
        h = base.conteos_pixeles(idx, real)
        cuentas.append(h)
        r = metadata[n]
        campo = (r["pozo"], r["x"], r["y"])
        campos[campo] = campos.get(campo, 0) + h
        objetos += base.objetos(idx >= corte, real)
        por_imagen.append(dict(archivo=n, pozo=r["pozo"], x=r["x"], y=r["y"],
                               **base.metricas(h, protocolo["umbral"])))
    previo.guardar_npz(SALIDA/"histogramas.npz", nombres=np.array(nombres), hist=np.stack(cuentas))
    h_campos = np.stack(list(campos.values()))
    rng = np.random.default_rng(2026)
    intervalos = [base.metricas(h_campos[m].sum(axis=0), protocolo["umbral"])
                  for m in rng.integers(len(campos), size=(2000, len(campos)))]
    tp, fp, fn = map(int, objetos)
    return dict(
        mezcla=MEZCLA, umbral=protocolo["umbral"], imagenes=len(nombres), campos=len(campos),
        agrupado=base.metricas(h_campos.sum(axis=0), protocolo["umbral"]),
        intervalos_bootstrap_por_campo={k: np.quantile([m[k] for m in intervalos], [.025,.975]).tolist()
                                       for k in ("precision", "sensibilidad", "iou", "dice")},
        componentes_iou50=dict(tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp, 1), sensibilidad=tp/max(tp+fn, 1)),
        por_campo=[dict(pozo=k[0], x=k[1], y=k[2], **base.metricas(h, protocolo["umbral"]))
                   for k,h in campos.items()],
        por_imagen=por_imagen, protocolo_sha256=sha(SALIDA/"protocolo.json"), evaluado_utc=ahora(),
    )


def ejecutar():
    SALIDA.mkdir(exist_ok=True)
    archivo = SALIDA / "resultado.json"
    if archivo.exists():
        resultado = base.leer(archivo)
        if resultado["protocolo_sha256"] != sha(SALIDA/"protocolo.json"):
            raise ValueError("El resultado guardado no corresponde al protocolo.")
        return resultado
    desarrollo, prueba = base.inicializar()
    ajuste = sorted(desarrollo)
    protocolo = fijar(ajuste, prueba)
    carpeta, detector, fpn = ajustar(ajuste, protocolo)
    resultado = evaluar(prueba, protocolo, carpeta, detector, fpn)
    base.guardar(archivo, resultado)
    return resultado


if __name__ == "__main__":
    print(ejecutar()["agrupado"], flush=True)
