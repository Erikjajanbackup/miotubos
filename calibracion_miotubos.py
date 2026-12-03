"""Mezclas y calibración anidada, con campos internos separados del pozo externo."""

import argparse
from contextlib import contextmanager

import continuacion_miotubos as ronda
import cv2
import numpy as np
from scipy.special import expit, logit
from scipy.stats import spearmanr
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

previo = ronda.previo
base = ronda.base
torch = ronda.torch
SALIDA = ronda.SALIDA
INTERNO = SALIDA / "interno"
FPNS = ("resnet_fpn", "convnext_fpn")
REFERENCIA = "referencia"
MEZCLA_ANTERIOR = "ensamble_detector"
CLAVES_REF = ("etapas", "detector", REFERENCIA)
TABLA_LOGIT = logit((np.arange(256, dtype=np.float32)+.5)/256)


def limites_bins():
    """Obtener el primer logit float32 que entra en cada bin de la sigmoide."""
    bins = np.arange(1, 256)
    bajo, alto = np.full(255, -16.), np.full(255, 16.)
    for _ in range(64):
        centro = (bajo+alto)*.5
        supera = previo.a_bins(expit(centro.astype(np.float32))) >= bins
        bajo = np.where(supera, bajo, centro)
        alto = np.where(supera, centro, alto)
    return alto.astype(np.float32)


LIMITES_BINS = limites_bins()
PANELES = {"1-061", "1-047", "1-046", "2-052", "2-043", "3-044", "3-024"}


def clave(nombre):
    return ronda.hashlib.sha256(nombre.encode("utf-8")).hexdigest()[:20]


def leer_png(ruta):
    dato = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
    if dato is None:
        raise OSError(ruta)
    return dato


def empaquetar(ruta, mapas):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temp = ruta.with_suffix(".tmp.npy")
    np.save(temp, np.stack(mapas), allow_pickle=False)
    temp.replace(ruta)


@contextmanager
def carpeta_legacy(carpeta):
    anterior = base.SALIDA
    base.SALIDA = carpeta
    try:
        yield
    finally:
        base.SALIDA = anterior


def restaurar_detector(ruta):
    ck = torch.load(ruta, weights_only=True, map_location="cpu")
    modelo = previo.construir(previo.DETECTOR, ck["media"], ck["desv"])
    modelo.load_state_dict(ck["estado"])
    return modelo.eval(), ck["media"], ck["desv"]


def referencias(i, imagenes, destino, legado, ruta_detector):
    pendientes = [n for n in imagenes if not (destino / f"{clave(n)}.npy").exists()]
    if not pendientes:
        return
    with carpeta_legacy(legado):
        temprano, tardio = [previo.cargar_ensamble(i, ep) for ep in (20, 32)]
    detector, media, desv = restaurar_detector(ruta_detector)
    for j, (n, (im, _)) in enumerate(previo.cargar_imagenes(pendientes), 1):
        etapas = previo.a_bins(.5*(previo.probabilidad_ensamble(temprano, im) +
                                     previo.probabilidad_ensamble(tardio, im)))
        base.MEDIA, base.DESV = media, desv
        cajas = previo.raster_detector(detector, im)
        mixto = cv2.addWeighted(etapas, .8, cajas, .2, 0)
        empaquetar(destino / f"{clave(n)}.npy", (etapas, cajas, mixto))
        if j % 15 == 0 or j == len(pendientes):
            print("referencia", destino.name, j, "/", len(pendientes), flush=True)
    del temprano, tardio, detector
    torch.cuda.empty_cache()


def mapas_ref(carpeta, nombre):
    mapa = np.load(carpeta / f"{clave(nombre)}.npy", allow_pickle=False, mmap_mode="r")
    if mapa.dtype != np.uint8 or mapa.ndim != 3 or len(mapa) != len(CLAVES_REF):
        raise ValueError(nombre)
    return dict(zip(CLAVES_REF, mapa))


def obtener_muestras(i):
    filas = base.leer(previo.SALIDA / f"pliegue{i}_imagenes.json")
    return {r["imagen"]: r["panel"] for r in filas if r["panel"] in PANELES}


def guardar_muestra(etapa, panel, mapas):
    ruta = SALIDA / "mapas_muestras" / panel / f"{etapa}.npz"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    previo.guardar_npz(ruta, **mapas)


def plegar(nombres, obtener, muestras=None, etapa=None):
    hs = {}
    for j, (n, (im, real)) in enumerate(previo.cargar_imagenes(nombres), 1):
        mapas = obtener(n, im)
        if muestras is not None and n in muestras:
            guardar_muestra(etapa, muestras[n], mapas)
        for k, mapa in mapas.items():
            h = base.conteos_pixeles(mapa, real)
            hs.setdefault(k, []).append(h)
        if j % 25 == 0 or j == len(nombres):
            print("histogramas", j, "/", len(nombres), flush=True)
    return {k: np.stack(v) for k, v in hs.items()}


def mezclar(a, b, peso):
    return cv2.addWeighted(a, 1-peso, b, peso, 0)


def resumir(hist):
    referencia = previo.leer_hist()[MEZCLA_ANTERIOR]
    p_ref = previo.punto(sum(a.sum(axis=0) for a in referencia.values()))
    anterior = base.leer(previo.SALIDA / "resultados.json")
    p_min, dice_min = anterior["piso_precision"], anterior["piso_dice"]
    p_estricto, d_estricto = p_ref["precision"]-.03, p_ref["dice"]-.02
    r = {}
    for k, folds in hist.items():
        h = [f.sum(axis=0) for f in folds]
        global_h = sum(h)
        op = previo.punto(global_h)
        limitado = previo.punto(global_h, piso_precision=p_min, piso_dice=dice_min)
        estricto = previo.punto(global_h, piso_precision=p_estricto, piso_dice=d_estricto)
        r[k] = dict(en_50=op, con_pisos=limitado, con_pisos_estrictos=estricto,
                    pliegues=[base.metricas(f, op["umbral"]) for f in h])
    return dict(referencia=p_ref, piso_precision=p_min, piso_dice=dice_min,
                piso_precision_estricto=p_estricto, piso_dice_estricto=d_estricto, resultados=r)


def cargar_hist_patron(patron):
    hist = {}
    for i in (1, 2, 3):
        with np.load(SALIDA / patron.format(i=i)) as z:
            for k in z.files:
                if k != "nombres":
                    hist.setdefault(k, []).append(z[k].copy())
    return hist


def resumir_modelos_guardados():
    """Agrupar sólo resultados completos, sin volver a ejecutar una predicción."""
    disponibles = {
        k:[i for i in (1,2,3) if (SALIDA/f"pliegue{i}_{k}.npz").exists()]
        for k in ronda.VARIANTES
    }
    completos = [k for k,indices in disponibles.items() if len(indices)==3]
    for i in (1,2,3):
        with np.load(previo.SALIDA/f"pliegue{i}_promedio_checkpoints.npz") as archivo:
            nombres = archivo["nombres"]
            h = {REFERENCIA:archivo[MEZCLA_ANTERIOR]}
        for k in completos:
            with np.load(SALIDA/f"pliegue{i}_{k}.npz") as z:
                np.testing.assert_array_equal(z["nombres"],nombres)
                np.testing.assert_array_equal(z["hist"].sum(2),h[REFERENCIA].sum(2))
                h[k] = z["hist"]
        previo.guardar_npz(SALIDA/f"pliegue{i}_modelos.npz",nombres=nombres,**h)
    r = resumir(cargar_hist_patron("pliegue{i}_modelos.npz"))
    r["pliegues_completados"] = disponibles
    base.guardar(SALIDA/"modelos.json",r)


def fase_mezclas():
    legado = base.SALIDA
    for i, _, val, _ in ronda.cohortes():
        destino = SALIDA / f"pliegue{i}_mezclas.npz"
        if destino.exists():
            continue
        carpeta = SALIDA / "mapas_referencia" / f"pliegue{i}"
        referencias(i, val, carpeta, legado, previo.ruta_modelo(i, previo.DETECTOR))

        def obtener(n, _):
            ref = mapas_ref(carpeta, n)[REFERENCIA]
            mapas = {k: leer_png(SALIDA / f"mapas_{k}" / f"{clave(n)}.png") for k in ronda.INICIALES}
            salida = {REFERENCIA: ref}
            for k, m in mapas.items():
                salida[k] = m
                for porcentaje in (15, 30, 45):
                    salida[f"ref_{k}_{porcentaje}"] = mezclar(ref, m, porcentaje/100)
            media = cv2.addWeighted(mapas[FPNS[0]], .5, mapas[FPNS[1]], .5, 0)
            salida["ref_dos_fpn_35"] = mezclar(ref, media, .35)
            media_total = np.rint(np.mean(list(mapas.values()), axis=0, dtype=np.float32)).astype(np.uint8)
            salida["ref_cuatro_fpn_45"] = mezclar(ref, media_total, .45)
            return salida

        hist = plegar(val, obtener, obtener_muestras(i), "mezclas")
        with np.load(previo.SALIDA / f"pliegue{i}_promedio_checkpoints.npz") as z:
            np.testing.assert_array_equal(z["nombres"], val)
            np.testing.assert_array_equal(z[MEZCLA_ANTERIOR], hist[REFERENCIA])
        previo.guardar_npz(destino, nombres=np.array(val), **hist)
    base.guardar(SALIDA / "mezclas.json", resumir(cargar_hist_patron("pliegue{i}_mezclas.npz")))


def partido_anidado(i, train, externo, meta):
    ajuste, reserva = previo.separar_calibracion(train, meta)
    grupos = {}
    for n in reserva:
        r = meta[n]
        grupos.setdefault((r["pozo"], r["x"], r["y"]), []).append(n)
    campos = sorted(grupos, key=lambda g: ronda.hashlib.sha256(f"umbral/{i}/{g}".encode()).digest())
    corte = len(campos)//2
    meta_fit = sorted(n for g in campos[:corte] for n in grupos[g])
    umbral = sorted(set(reserva)-set(meta_fit))
    partes = (ajuste, meta_fit, umbral, externo)
    assert all(partes)
    assert sum(map(len, partes)) == len(set().union(*map(set, partes)))
    assert {meta[n]["pozo"] for n in externo}.isdisjoint(meta[n]["pozo"] for n in train)
    return ajuste, meta_fit, umbral


def entrenar_interno(i, ajuste):
    INTERNO.mkdir(parents=True, exist_ok=True)
    firma = ronda.firma(ajuste)
    ruta_firma = INTERNO / f"pliegue{i}_ajuste.json"
    if ruta_firma.exists() and base.leer(ruta_firma)["firma"] != firma:
        raise ValueError("Cambió la partición anidada")
    base.guardar(ruta_firma, dict(firma=firma, nombres=ajuste))
    base_legacy = INTERNO / "legado"
    base_legacy.mkdir(exist_ok=True)
    candidatos = [a for a in base.REDES if not all(
        (base_legacy / f"pliegue{i}_{a}_{ep}.pt").exists() for ep in (20, 32))]
    if candidatos:
        nativos, reducidos = base.cargar(ajuste)
        base.normalizacion(ajuste, reducidos)
        with carpeta_legacy(base_legacy):
            for a in candidatos:
                base.entrenar(a, 41+i, ajuste, nativos, reducidos, (20, 32), f"pliegue{i}")
        base.entrenamiento.clear()
        del nativos, reducidos
    ruta_detector = INTERNO / f"pliegue{i}_{previo.DETECTOR}.pt"
    if not ruta_detector.exists():
        previo.entrenar_detector(i, ajuste, ruta_detector)
    for variante in FPNS:
        ruta = INTERNO / f"pliegue{i}_{variante}.pt"
        ronda.entrenar(variante, ajuste, ruta, 5200+i)
    return base_legacy, ruta_detector


def datos_internos(i, nombres, carpeta, legado, detector):
    referencias(i, nombres, carpeta / REFERENCIA, legado, detector)
    for k in FPNS:
        ruta = INTERNO / f"pliegue{i}_{k}.pt"
        carpeta_fpn = carpeta / k
        pendientes = [n for n in nombres if not (carpeta_fpn / f"{clave(n)}.npy").exists()]
        if not pendientes:
            continue
        modelo = ronda.restaurar(k, ruta)
        for n, (im, _) in previo.cargar_imagenes(pendientes):
            idx = ronda.prediccion(modelo, im, ronda.VARIANTES[k][1], True)
            empaquetar(carpeta_fpn / f"{clave(n)}.npy", (idx,))
        del modelo
        torch.cuda.empty_cache()


def canales(n, carpeta):
    ref = mapas_ref(carpeta / REFERENCIA, n)
    fpns = {k: np.load(carpeta / k / f"{clave(n)}.npy", allow_pickle=False, mmap_mode="r")[0] for k in FPNS}
    return {**ref, **fpns}


def reducir(im):
    return base.remuestrear(im, .5, cv2.INTER_AREA)


def puntaje_logit(idx):
    return TABLA_LOGIT[idx]


def bins_logit(score):
    return np.searchsorted(LIMITES_BINS, score, side="right").astype(np.uint8)


def caracteristicas(im, mapas):
    puntuaciones = [puntaje_logit(reducir(mapas[k])) for k in (REFERENCIA, "detector", *FPNS)]
    primario = puntuaciones[0]
    gris = reducir(im).astype(np.float32)/255
    residual = gris - cv2.GaussianBlur(gris, (0, 0), 16)
    contraste = cv2.boxFilter(residual, -1, (9, 9))
    energia = cv2.boxFilter(residual**2, -1, (9, 9))
    soporte = cv2.boxFilter(primario, -1, (15, 15))
    acuerdo = np.minimum(puntuaciones[2], puntuaciones[3])
    alto = np.full_like(gris, np.quantile(primario[::4, ::4], .99))
    return np.stack((*puntuaciones, contraste, np.sqrt(np.maximum(energia, 0)),
                     soporte, acuerdo, alto, primario*alto), axis=-1)


def entrenar_calibrador(i, nombres, carpeta):
    rng = np.random.default_rng(6200+i)
    muestras, labels = [], []
    for n, (im, real) in previo.cargar_imagenes(nombres):
        x = caracteristicas(im, canales(n, carpeta))
        y = cv2.resize(real, x.shape[1::-1], interpolation=cv2.INTER_NEAREST_EXACT).ravel()
        lugares = rng.choice(y.size, size=min(18000, y.size), replace=False)
        muestras.append(x.reshape(-1, x.shape[-1])[lugares])
        labels.append(y[lugares])
    x = np.concatenate(muestras)
    y = np.concatenate(labels)
    scaler = StandardScaler().fit(x)
    modelo = LogisticRegression(C=.03, max_iter=180).fit(scaler.transform(x), y)
    peso = (modelo.coef_[0]/scaler.scale_).astype(np.float32)
    sesgo = float(modelo.intercept_[0] - peso @ scaler.mean_)
    return peso, sesgo


def candidatos(n, im, carpeta, calibrador):
    mapas = canales(n, carpeta)
    ref = mapas[REFERENCIA]
    fpn = mezclar(mapas[FPNS[0]], mapas[FPNS[1]], .5)
    peso, sesgo = calibrador
    x = caracteristicas(im, mapas)
    score = (x @ peso) + sesgo
    expandido = cv2.resize(score, im.shape[::-1], interpolation=cv2.INTER_LINEAR)
    ajustado = .65*expandido + .35*puntaje_logit(ref)
    armonizado = (puntaje_logit(ref)*.60 +
                  .20*puntaje_logit(mapas[FPNS[0]]) + .20*puntaje_logit(mapas[FPNS[1]]))
    return {REFERENCIA: ref, "ref_fpn_fixed": mezclar(ref, fpn, .4),
            "ref_resnet_fixed": mezclar(ref, mapas[FPNS[0]], .3),
            "ref_convnext_fixed": mezclar(ref, mapas[FPNS[1]], .3),
            "ref_fpn_logits": bins_logit(armonizado),
            "calibrador": bins_logit(expandido),
            "calibrador_con_detalle": bins_logit(ajustado)}


def agregar(filas):
    tp, fp, fn = map(int, np.sum([[m["tp"], m["fp"], m["fn"]] for m in filas], axis=0))
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp, 1), sensibilidad=tp/max(tp+fn, 1),
                iou=tp/max(tp+fp+fn, 1), dice=2*tp/max(2*tp+fp+fn, 1),
                ap_media=float(np.mean([m["ap"] for m in filas])))


def fase_anidada():
    resultados = []
    for i, train, externo, meta in ronda.cohortes():
        ruta_res = INTERNO / f"pliegue{i}_resultado.json"
        if ruta_res.exists():
            resultados.append(base.leer(ruta_res))
            continue
        ajuste, meta_fit, umbral = partido_anidado(i, train, externo, meta)
        legado, detector = entrenar_interno(i, ajuste)
        carpeta = INTERNO / f"pliegue{i}_mapas"
        datos_internos(i, sorted(meta_fit+umbral), carpeta, legado, detector)
        pesos = entrenar_calibrador(i, meta_fit, carpeta)

        def obtener(n, im):
            return candidatos(n, im, carpeta, pesos)

        h_umbral = plegar(umbral, obtener)
        derivadas = {k: previo.punto(v.sum(axis=0)) for k, v in h_umbral.items()}
        margen = {k: previo.punto(v.sum(axis=0), objetivo=.55) for k, v in h_umbral.items()}
        mejor = max(derivadas, key=lambda k: (derivadas[k]["precision"], derivadas[k]["ap"]))
        congelar = dict(mejor=mejor, umbrales=derivadas, umbrales_55=margen, ajuste=ajuste, calibrador=meta_fit,
                        umbral=umbral, externo=externo, coeficientes=pesos[0].tolist(), intercepto=pesos[1])
        base.guardar(INTERNO / f"pliegue{i}_decision.json", congelar)
        datos_internos(i, externo, carpeta, legado, detector)
        h_externo = plegar(externo, obtener)
        previo.guardar_npz(INTERNO / f"pliegue{i}_externo.npz", nombres=np.array(externo), **h_externo)
        medidas = {k: base.metricas(h.sum(axis=0), derivadas[k]["umbral"]) for k, h in h_externo.items()}
        medidas_55 = {k: base.metricas(h.sum(axis=0), margen[k]["umbral"]) for k, h in h_externo.items()}
        reg = dict(i=i, n=[len(s) for s in (ajuste, meta_fit, umbral, externo)],
                   mejor=mejor, calibracion=derivadas, calibracion_55=margen,
                   externo=medidas, externo_55=medidas_55)
        base.guardar(ruta_res, reg)
        resultados.append(reg)
        print("anidada", i, mejor, medidas[mejor], flush=True)
    agregado = {k: agregar([reg["externo"][k] for reg in resultados]) for k in resultados[0]["externo"]}
    agregado["seleccion_interna"] = agregar([reg["externo"][reg["mejor"]] for reg in resultados])
    agregado_55 = {k: agregar([reg["externo_55"][k] for reg in resultados]) for k in resultados[0]["externo_55"]}
    agregado_55["seleccion_interna"] = agregar([reg["externo_55"][reg["mejor"]] for reg in resultados])
    base.guardar(SALIDA / "anidada.json", dict(pliegues=resultados, agregado=agregado, agregado_55=agregado_55))


def diagnostico_fotometrico():
    """Comparar el nivel de gris con el bin mediano de los píxeles positivos."""
    meta = {r["archivo"]:r for r in base.leer(ronda.MANIFIESTO)["desarrollo_elegible_placa_1"]}
    filas = []
    for i in (1,2,3):
        with np.load(previo.SALIDA/f"pliegue{i}_promedio_checkpoints.npz") as z:
            for n,h in zip(z["nombres"].tolist(),z[MEZCLA_ANTERIOR]):
                gris = np.load(ronda.ruta_cache(n,.5),allow_pickle=False,mmap_mode="r")[0]
                sub = gris[::8,::8].astype(np.float32)
                q10,q50,q90 = np.percentile(sub,[10,50,90])
                detalle = np.median(np.abs(np.diff(sub,axis=1)))
                positivo = h[1].sum()
                bin_mediano = np.searchsorted(h[1].cumsum(),(positivo+1)//2) if positivo else None
                filas.append(dict(pozo=meta[n]["pozo"],nivel=float(q50),rango=float(q90-q10),
                                  detalle=float(detalle),positivo=int(positivo),
                                  mediana_positiva=int(bin_mediano) if positivo else None))
    por_pozo = {}
    for pozo in sorted({r["pozo"] for r in filas}):
        grupo = [r for r in filas if r["pozo"]==pozo]
        por_pozo[pozo] = dict(n=len(grupo),con_positivos=sum(r["positivo"]>0 for r in grupo))
        for k in ("nivel","rango","detalle","mediana_positiva"):
            datos = [r[k] for r in grupo if r[k] is not None]
            por_pozo[pozo][k] = float(np.median(datos)) if datos else None
    positivos = [r for r in filas if r["positivo"]>0]
    correlaciones = {k:float(spearmanr([r[k] for r in positivos],
                                     [r["mediana_positiva"] for r in positivos]).statistic)
                     for k in ("nivel","rango","detalle","positivo")}
    base.guardar(SALIDA/"diagnostico_calibracion.json",dict(por_pozo=por_pozo,correlaciones=correlaciones))


def auditar_repetidos():
    filas = base.leer(base.RAIZ/"data/auditoria_campos.json")["coincidencias"]
    excluidos = set(base.leer(ronda.EXCLUSIONES)["archivos"])
    nombres = {r["archivo"] for r in base.leer(ronda.MANIFIESTO)["desarrollo_elegible_placa_1"]} - excluidos
    pares = [(r["archivo_a"],r["archivo_b"]) for r in filas
             if r["archivo_a"] in nombres and r["archivo_b"] in nombres]
    sift = cv2.SIFT_create(nfeatures=650,contrastThreshold=.018)
    clahe = cv2.createCLAHE(clipLimit=2,tileGridSize=(8,8))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    caracteristicas = {}
    cv2.setNumThreads(3)
    for n in sorted({n for par in pares for n in par}):
        with Image.open(base.DATOS/"images"/n) as original:
            baja = np.array(original.convert("L").resize((576,432),Image.Resampling.BOX))
        k,d = sift.detectAndCompute(clahe.apply(baja),None)
        caracteristicas[n] = np.array([a.pt for a in k]),d
    medidas, errores = [], []
    for a,b in pares:
        p_a,d_a = caracteristicas[a]
        p_b,d_b = caracteristicas[b]
        if d_a is None or d_b is None or len(d_b)<2:
            errores.append([a,b])
            continue
        firmes = [m for m,z in matcher.knnMatch(d_a,d_b,k=2) if m.distance<.75*z.distance]
        if len(firmes)<18:
            errores.append([a,b])
            continue
        ori = np.array([p_a[m.queryIdx] for m in firmes])
        dest = np.array([p_b[m.trainIdx] for m in firmes])
        matriz, valido = cv2.estimateAffinePartial2D(ori,dest,method=cv2.RANSAC,
                                                   ransacReprojThreshold=2.5,maxIters=2000)
        if matriz is None or int(valido.sum())<18 or valido.mean()<.65:
            errores.append([a,b])
            continue
        _,ma = np.load(ronda.ruta_cache(a,.5),allow_pickle=False,mmap_mode="r")
        _,mb = np.load(ronda.ruta_cache(b,.5),allow_pickle=False,mmap_mode="r")
        factor = mb.shape[1]/576
        matriz[:,2] = matriz[:,2]*factor + (np.eye(2)-matriz[:,:2]) @ np.full(2,(factor-1)/2)
        forma = mb.shape[::-1]
        dominio = cv2.warpAffine(np.ones_like(ma),matriz,forma,flags=cv2.INTER_NEAREST)!=0
        vista_a = (cv2.warpAffine(ma,matriz,forma,flags=cv2.INTER_NEAREST)!=0) & dominio
        vista_b = (mb!=0) & dominio
        inter = int(np.count_nonzero(vista_a&vista_b))
        union = int(np.count_nonzero(vista_a|vista_b))
        medidas.append(dict(a=a,b=b,puntos=int(valido.sum()),cobertura=float(dominio.mean()),
                            iou=inter/union if union else None,area_a=int(vista_a.sum()),
                            area_b=int(vista_b.sum()),matriz=matriz.tolist()))
    con_fg = sorted(r["iou"] for r in medidas if r["iou"] is not None)
    base.guardar(SALIDA/"auditoria_repetidos.json",
                 dict(pares=len(pares),registrados=len(medidas),con_positivos=len(con_fg),
                      iou_positivos=np.quantile(con_fg,[0,.25,.50,.75,1]).tolist() if con_fg else [],
                      fallidos=errores,detalles=medidas))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fase", choices=("mezclas", "anidada", "diagnostico", "repetidos", "modelos_guardados"))
    opciones = parser.parse_args()
    if opciones.fase == "mezclas":
        fase_mezclas()
    elif opciones.fase == "anidada":
        fase_anidada()
    elif opciones.fase == "diagnostico":
        diagnostico_fotometrico()
    elif opciones.fase == "repetidos":
        auditar_repetidos()
    else:
        resumir_modelos_guardados()
