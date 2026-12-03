"""Validación por pozo y evaluación con una configuración fijada antes de abrir la Placa 2."""
import argparse
import ast
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timezone

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / ".torch-cuda"))
import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn

DATOS = RAIZ / "vt" / "vt"
SALIDA = RAIZ / "modelos_avanzados" / "mejora_por_placa"
DISPOSITIVO = torch.device("cuda")
PARCHE = HALF = 320
FINE = 448
LOTE = LOTE_PLIEGUE = 6
POZOS = (("A2",), ("A3", "B3", "B1"), ("A1", "B2"))
REDES = ("resnet34_unet", "convnext_unet")
DETALLE = "resnet34_nativa"
EPOCAS_DETALLE = 16
EPOCAS = (8, 20, 32)
CANDIDATOS = [(e, tta, peso) for e in EPOCAS for tta, peso in
              ([(False, .75)] if e == 8 else [(False, .75), (True, .75), (True, .50)])]


def leer(ruta):
    return json.loads(ruta.read_text(encoding="utf-8"))


def guardar(ruta, datos):
    temporal = ruta.with_suffix(".tmp")
    temporal.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")
    temporal.replace(ruta)


def inicializar():
    # Reutilizar exactamente las arquitecturas, aumentos y pérdida del notebook.
    celdas = {c["id"]: "".join(c["source"]) for c in leer(RAIZ / "paso_4_unet.ipynb")["cells"]}
    nombres = {"normalizar", "lote_parches", "perdida", "predecir", "Residual", "Decodificador",
               "ResNet34UNet", "construir_avanzado", "EncoderMultiescala", "cargar_original",
               "remuestrear", "ubicar_parche", "preparar_lote"}
    for clave in ("unet-4", "unet-6", "avanzado-3", "multiescala-2", "prec30-2"):
        arbol = ast.parse(celdas[clave])
        arbol.body = [n for n in arbol.body if getattr(n, "name", None) in nombres]
        exec(compile(arbol, clave, "exec"), globals())
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(6)
    cv2.setNumThreads(2)
    torch.set_float32_matmul_precision("high")
    SALIDA.mkdir(exist_ok=True)
    reserva = leer(RAIZ / "data/reserva_por_placa.json")
    excluir = set(leer(RAIZ / "data/mascaras_en_revision.json")["archivos"])
    desarrollo = {r["archivo"]: r["pozo"] for r in reserva["desarrollo_elegible_placa_1"] if r["archivo"] not in excluir}
    prueba = reserva["prueba_reservada_placa_2"]
    assert len(desarrollo) == 257 and len(prueba) == 23
    assert not set(desarrollo).intersection(r["archivo"] for r in prueba)
    assert {r["placa_id"] for r in prueba}.isdisjoint(r["placa_id"] for r in reserva["desarrollo_elegible_placa_1"])
    assert sorted(p for grupo in POZOS for p in grupo) == sorted(set(desarrollo.values()))
    return desarrollo, prueba


def cargar(nombres):
    nativos, reducidos = {}, {}
    for n in sorted(nombres):
        im, mask = cargar_original(n)
        assert im.shape == mask.shape and mask.max() <= 1
        media = remuestrear(im, .5, cv2.INTER_AREA)
        target = cv2.resize(mask, media.shape[::-1], interpolation=cv2.INTER_NEAREST)
        nativos[n] = im, mask
        reducidos[n] = media, target, np.flatnonzero(target).astype(np.int32)
    return nativos, reducidos


def normalizacion(nombres, reducidos):
    global MEDIA, DESV, entrenamiento
    entrenamiento = [reducidos[n] for n in nombres]
    sub = np.stack([im[::16, ::16] for im, _, _ in entrenamiento]).astype(np.float32) / 255
    MEDIA, DESV = float(sub.mean()), float(sub.std())


def corregir_iluminacion(im):
    """Estimar el fondo de iluminación a baja resolución, únicamente en esa imagen."""
    mini = remuestrear(im, 1/16, cv2.INTER_AREA).astype(np.float32)
    fondo = cv2.resize(cv2.GaussianBlur(mini, (0, 0), 6), im.shape[::-1], interpolation=cv2.INTER_LINEAR)
    corregida = im - .75*fondo
    bajo, alto = np.percentile(corregida[::8, ::8], [10, 90])
    centro = np.median(corregida[::8, ::8])
    return np.clip(150 + (corregida-centro)*80/max(20, alto-bajo), 0, 255).astype(np.uint8)


class ImagenesCorregidas:
    """Caché temporal en disco para consultar parches sin duplicar todas las imágenes en RAM."""
    def __init__(self, nativos, directorio):
        self.nativos = nativos
        self.directorio = Path(directorio)

    def __getitem__(self, nombre):
        ruta = self.directorio / (nombre + ".npy")
        if not ruta.exists():
            np.save(ruta, corregir_iluminacion(self.nativos[nombre][0]))
        return np.load(ruta, mmap_mode="r")


def lote_nativo(rng, ajuste, nativos, corregidas):
    # Ventana de 448 píxeles originales y misma política de rotación y muestreo positivo.
    x = np.empty((LOTE,1,FINE,FINE), np.float32)
    y = np.empty_like(x)
    for i, k in enumerate(rng.integers(len(ajuste), size=LOTE)):
        nombre, (media, _, positivos) = ajuste[k]
        im, mask = corregidas[nombre], nativos[nombre][1]
        if i % 4 and positivos.size:
            cy,cx = divmod(int(rng.choice(positivos)), media.shape[1])
            dy,dx = rng.integers(FINE//4, 3*FINE//4, size=2)
            j,l = np.clip(2*cy-dy,0,im.shape[0]-FINE),np.clip(2*cx-dx,0,im.shape[1]-FINE)
        else:
            j,l = rng.integers(im.shape[0]-FINE+1),rng.integers(im.shape[1]-FINE+1)
        ventana = np.s_[j:j+FINE,l:l+FINE]
        rot = int(rng.integers(4))
        a = np.rot90(normalizar(im[ventana]),rot)*rng.uniform(.82,1.18)+rng.uniform(-.25,.25)
        b = np.rot90(mask[ventana],rot)
        if rng.random() < .5:
            a,b = np.fliplr(a),np.fliplr(b)
        x[i,0],y[i,0] = a,b
    return torch.from_numpy(x).to(DISPOSITIVO),torch.from_numpy(y).to(DISPOSITIVO)


def entrenar(arq, semilla, nombres, nativos, reducidos, etapas, prefijo, corregidas=None):
    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    modelo = construir_avanzado(REDES[0] if arq == DETALLE else arq)
    encoder = list(modelo.encoder.parameters())
    ids = {id(p) for p in encoder}
    optim = torch.optim.AdamW([{"params": encoder}, {"params": [p for p in modelo.parameters() if id(p) not in ids]}],
                              weight_decay=1e-4)
    ajuste = [(n, reducidos[n]) for n in nombres]
    inicio = time.monotonic()
    for ep in range(1, max(etapas) + 1):
        # Ocho épocas de referencia y después decaimiento coseno hasta la época 32.
        factor = 1 if ep <= 8 else .18 + .82 * (1 + math.cos(math.pi * (ep-8)/24)) / 2
        for grupo, lr in zip(optim.param_groups, (.00012, .0007)):
            grupo["lr"] = lr * factor
        for _ in range(24):
            if arq == DETALLE:
                x, y = lote_nativo(rng, ajuste, nativos, corregidas)
            elif arq == REDES[0]:
                x, y = lote_parches(rng, True, tamano=HALF, tamano_lote=LOTE, fotometria=True)
            else:
                x, y, _ = preparar_lote(rng, ajuste, nativos if ep > 4 else None)
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = modelo(x.contiguous(memory_format=torch.channels_last))
            loss = perdida(logits.float(), y, True)
            loss.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 5)
            optim.step()
        if ep in etapas:
            archivo = SALIDA / f"{prefijo}_{arq}_{ep}.pt"
            temporal = archivo.with_suffix(".pt.tmp")
            torch.save({"estado": modelo.state_dict(), "media": MEDIA, "desv": DESV, "arquitectura": arq,
                        "epocas": ep, "semilla": semilla}, temporal)
            temporal.replace(archivo)
            print(prefijo, arq, ep, "épocas", round(time.monotonic()-inicio), "s", flush=True)


def restaurar(arq, ep, prefijo):
    global MEDIA, DESV
    ck = torch.load(SALIDA / f"{prefijo}_{arq}_{ep}.pt", map_location="cpu", weights_only=True)
    MEDIA, DESV = ck["media"], ck["desv"]
    modelo = construir_avanzado(REDES[0] if arq == DETALLE else arq, preentrenar=False)
    modelo.load_state_dict(ck["estado"])
    return modelo.eval()


def vistas(modelo, im, forma, tta):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        base = predecir(modelo, im)
        promedio = .5 * (base + predecir(modelo, np.fliplr(im).copy())[:, ::-1]) if tta else base
    def ampliar(p):
        return cv2.resize(p, forma[::-1], interpolation=cv2.INTER_NEAREST_EXACT)
    return ampliar(base), ampliar(promedio) if tta else None


def vista_elegida(modelo, im, forma, tta):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prob = predecir(modelo, im)
        if tta:
            prob += predecir(modelo, np.fliplr(im).copy())[:, ::-1]
            prob *= .5
    return cv2.resize(prob, forma[::-1], interpolation=cv2.INTER_NEAREST_EXACT)


def conteos_pixeles(idx, real):
    if idx.size >= 2**24:
        return np.stack((np.bincount(idx.ravel(), minlength=256),
                         np.bincount(idx[real != 0], minlength=256)))
    # Los recuentos enteros de una imagen caben exactamente en los bins float32 de OpenCV.
    return np.stack([cv2.calcHist([idx],[0],mask,[256],[0,256]).ravel()
                     for mask in (None,real)]).astype(np.int64)


def clave(e, t, w):
    return f"ep{e}_flip{int(t)}_conv{round(w*100)}"


def evaluar(nombres, candidatos, prefijo, nativos, reducidos):
    histogramas = {}
    for ep in sorted({c[0] for c in candidatos}):
        opciones = [c for c in candidatos if c[0] == ep]
        con_flip = any(c[1] for c in opciones)
        r, c = [restaurar(a, ep, prefijo) for a in REDES]
        for n in nombres:
            im, real = nativos[n]
            res = vistas(r, reducidos[n][0], real.shape, con_flip)
            conv = vistas(c, remuestrear(im, .7, cv2.INTER_AREA), real.shape, con_flip)
            for e, t, w in opciones:
                key = clave(e, t, w)
                prob = res[int(t)] * (1-w) + conv[int(t)] * w
                idx = np.minimum(prob * 256, 255).astype(np.uint8)
                hist = conteos_pixeles(idx, real)
                histogramas.setdefault(key, {})[n] = hist
        del r, c
        torch.cuda.empty_cache()
        print(prefijo, "evaluación", ep, "épocas completa", flush=True)
    return histogramas


def metricas(h, umbral=None):
    pred, tp = h[:, ::-1].cumsum(axis=1)
    pr = tp / np.maximum(pred, 1)
    rec = tp / max(tp[-1], 1)
    if umbral is None:
        i = max(np.flatnonzero(rec >= .3), key=lambda j: (pr[j], rec[j]))
    else:
        i = 255 - round(umbral * 256)
    return dict(ap=float(pr @ np.diff(rec, prepend=0)), umbral=(255-int(i))/256,
                precision=float(pr[i]), sensibilidad=float(rec[i]),
                iou=float(tp[i]/max(1, pred[i]+tp[-1]-tp[i])),
                dice=float(2*tp[i]/max(1, pred[i]+tp[-1])),
                tp=int(tp[i]), fp=int(pred[i]-tp[i]), fn=int(tp[-1]-tp[i]))


def ejecutar_cv(dev, nativos, reducidos):
    for fold, pozos in enumerate(POZOS, 1):
        prefix = f"pliegue{fold}"
        salida = SALIDA / (prefix + ".npz")
        if salida.exists():
            continue
        ajuste = sorted(n for n in dev if dev[n] not in pozos)
        val = sorted(set(dev)-set(ajuste))
        assert {dev[n] for n in ajuste}.isdisjoint(dev[n] for n in val)
        normalizacion(ajuste, reducidos)
        for arq in REDES:
            if not all((SALIDA / f"{prefix}_{arq}_{e}.pt").exists() for e in EPOCAS):
                entrenar(arq, 41+fold, ajuste, nativos, reducidos, EPOCAS, prefix)
        hist = evaluar(val, CANDIDATOS, prefix, nativos, reducidos)
        np.savez_compressed(salida, nombres=np.array(val), **{k: np.stack([v[n] for n in val]) for k,v in hist.items()})
        for k, v in hist.items():
            m = metricas(sum(v.values()))
            print(prefix, k, round(m["precision"],4), round(m["ap"],4), flush=True)


def fijar():
    resumen = {}
    for conf in CANDIDATOS:
        k = clave(*conf)
        h = []
        for i in (1, 2, 3):
            with np.load(SALIDA / f"pliegue{i}.npz") as z:
                h.append(z[k].sum(axis=0))
        m = metricas(sum(h))
        m["pliegues_umbral_fijo"] = [metricas(a, m["umbral"]) for a in h]
        m["ap_media"] = float(np.mean([metricas(a)["ap"] for a in h]))
        resumen[k] = m
    mejor = max(CANDIDATOS, key=lambda c: (resumen[clave(*c)]["precision"], resumen[clave(*c)]["ap_media"]))
    k = clave(*mejor)
    config = dict(config=mejor, clave=k, umbral=resumen[k]["umbral"], desarrollo=resumen,
                  seleccion="Máxima precisión agrupada con sensibilidad >= 0.30; desempate por AP media.",
                  sha256_reserva=hashlib.sha256((RAIZ / "data/reserva_por_placa.json").read_bytes()).hexdigest())
    guardar(SALIDA / "decision_placa1.json", config)
    print("Selección", k, resumen[k], flush=True)
    return config


def predecir_nativa(modelo, im):
    # Franjas con contexto de 160 píxeles a ambos lados para limitar la VRAM.
    out = np.empty(im.shape, np.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for j in range(0, len(im), 640):
            fin = min(j+640, len(im))
            inicio_contexto = max(j-160, 0)
            p = predecir(modelo, im[inicio_contexto:min(fin+160, len(im))])
            out[j:fin] = p[j-inicio_contexto:fin-inicio_contexto]
    return out


def objetos(pred, real):
    # Comparación auxiliar de componentes conexas por coincidencia uno a uno, IoU >= 0.50.
    n, p = cv2.connectedComponents(pred.astype(np.uint8), connectivity=8)
    m, r = cv2.connectedComponents(real, connectivity=8)
    areas_p = np.bincount(p.ravel(), minlength=n)
    areas_r = np.bincount(r.ravel(), minlength=m)
    solape = (p > 0) & (r > 0)
    ids, inter = np.unique(p[solape].astype(np.int64)*m+r[solape], return_counts=True)
    a,b = np.divmod(ids,m)
    iou = inter / (areas_p[a] + areas_r[b] - inter)
    aceptados_p,aceptados_r = set(),set()
    for i in np.argsort(-iou):
        if iou[i] < .5:
            break
        if a[i] not in aceptados_p and b[i] not in aceptados_r:
            aceptados_p.add(a[i])
            aceptados_r.add(b[i])
    tp = len(aceptados_p)
    return np.array([tp, n-1-tp, m-1-tp])


def ponderacion_imagen(cuentas):
    """Reducir suavemente la confianza si el 1 % superior tiene evidencia débil."""
    cantidad = max(1, math.ceil(cuentas.sum()*.01))
    orden = cuentas[::-1]
    anteriores = orden.cumsum() - orden
    tomar = np.minimum(orden, np.maximum(cantidad-anteriores,0))
    confianza = (tomar @ np.arange(255,-1,-1)) / (cantidad*255)
    return np.floor(np.arange(256) * (.60+.40*confianza)).astype(np.uint8)


def evaluar_mezclas(nombres, base, prefix, nativos, reducidos, pesos, corregidas, umbral=None, ponderar=False):
    ep, tta, w = base
    r,c = [restaurar(a, ep, prefix) for a in REDES]
    detalle = restaurar(DETALLE, EPOCAS_DETALLE, prefix) if any(pesos) else None
    hist = {d: {} for d in pesos}
    instancias = np.zeros(3,np.int64)
    for n in nombres:
        im, real = nativos[n]
        p = vista_elegida(r, reducidos[n][0], real.shape, tta) * (1-w)
        p += vista_elegida(c, remuestrear(im,.7,cv2.INTER_AREA), real.shape, tta) * w
        local = predecir_nativa(detalle, corregidas[n]) if detalle is not None else None
        for d in pesos:
            mezcla = p if d == 0 else p*(1-d) + local*d
            idx = np.minimum(mezcla*256,255).astype(np.uint8)
            if ponderar:
                tabla = ponderacion_imagen(np.bincount(idx.ravel(), minlength=256))
                idx = tabla[idx]
            hist[d][n] = conteos_pixeles(idx, real)
            if umbral is not None:
                assert len(pesos) == 1
                instancias += objetos(idx >= round(umbral*256), real)
    return hist, instancias


def probar_detalle(dev, nativos, reducidos, corregidas, limite=None):
    config = leer(SALIDA / "decision_placa1.json")
    base = config["config"]
    pesos = (.25, .50)
    for i, pozos in enumerate(POZOS,1):
        if limite and datetime.now(timezone.utc) >= limite:
            print("Presupuesto de búsqueda agotado. Se conserva la comparación completa por pozos.",flush=True)
            return
        prefix = f"pliegue{i}"
        archivo = SALIDA / f"{prefix}_nativa_{clave(*base)}.npz"
        if archivo.exists():
            continue
        ajuste = sorted(n for n in dev if dev[n] not in pozos)
        val = sorted(set(dev)-set(ajuste))
        normalizacion(ajuste, reducidos)
        if not (SALIDA / f"{prefix}_{DETALLE}_{EPOCAS_DETALLE}.pt").exists():
            entrenar(DETALLE, 141+i, ajuste, nativos, reducidos, [EPOCAS_DETALLE], prefix, corregidas)
        if limite and datetime.now(timezone.utc) >= limite:
            return
        hist,_ = evaluar_mezclas(val, base, prefix, nativos, reducidos, pesos, corregidas)
        np.savez_compressed(archivo, nombres=np.array(val), **{str(d):np.stack([v[n] for n in val]) for d,v in hist.items()})
        print(prefix, "nativa", {d:round(metricas(sum(v.values()))["precision"],4) for d,v in hist.items()}, flush=True)
    config["peso_detalle"] = 0
    if limite and datetime.now(timezone.utc) >= limite:
        return
    k_base = clave(*base)
    config.update(clave=k_base, umbral=config["desarrollo"][k_base]["umbral"])
    for d in pesos:
        h = []
        for i in (1,2,3):
            with np.load(SALIDA / f"pliegue{i}_nativa_{k_base}.npz") as z:
                h.append(z[str(d)].sum(axis=0))
        m = metricas(sum(h))
        m["pliegues_umbral_fijo"] = [metricas(v,m["umbral"]) for v in h]
        m["ap_media"] = float(np.mean([metricas(v)["ap"] for v in h]))
        k = f"{k_base}_nativa{round(100*d)}"
        config["desarrollo"][k] = m
        actual = config["desarrollo"][config["clave"]]
        if (m["precision"],m["ap_media"]) > (actual["precision"],actual["ap_media"]):
            config.update(clave=k, umbral=m["umbral"], peso_detalle=d)
    guardar(SALIDA / "decision_placa1.json", config)
    print("Selección ampliada",config["clave"],config["umbral"],flush=True)


def probar_ponderacion():
    config = leer(SALIDA / "decision_placa1.json")
    if "ponderacion_imagen" in config:
        return
    base = clave(*config["config"])
    peso = config.get("peso_detalle",0)
    candidato = config["clave"] + "_ponderado"
    h = []
    for i in (1,2,3):
        nombre = f"pliegue{i}_nativa_{base}.npz" if peso else f"pliegue{i}.npz"
        with np.load(SALIDA / nombre) as z:
            por_imagen = z[str(peso) if peso else base]
            modificado = np.zeros_like(por_imagen)
            for j, (cuentas, aciertos) in enumerate(por_imagen):
                indices = ponderacion_imagen(cuentas)
                for k, pesos in enumerate((cuentas, aciertos)):
                    np.add.at(modificado[j,k], indices, pesos)
            np.savez_compressed(SALIDA / f"pliegue{i}_ponderado.npz", nombres=z["nombres"], hist=modificado)
        h.append(modificado.sum(axis=0))
    m = metricas(sum(h))
    m["pliegues_umbral_fijo"] = [metricas(v,m["umbral"]) for v in h]
    m["ap_media"] = float(np.mean([metricas(v)["ap"] for v in h]))
    config["desarrollo"][candidato] = m
    anterior = config["desarrollo"][config["clave"]]
    usar = (m["precision"],m["ap_media"]) > (anterior["precision"],anterior["ap_media"])
    config["ponderacion_imagen"] = usar
    if usar:
        config.update(clave=candidato, umbral=m["umbral"])
    guardar(SALIDA / "decision_placa1.json",config)
    print("Ponderación por imagen",usar,"| precisión",m["precision"],"AP medio",m["ap_media"],flush=True)


def ajustar_base_final(dev, nativos, reducidos, config):
    huella = hashlib.sha256((RAIZ / "data/reserva_por_placa.json").read_bytes()).hexdigest()
    if huella != config["sha256_reserva"]:
        raise ValueError("El manifiesto de placas cambió después de seleccionar la configuración.")
    for i, pozos in enumerate(POZOS,1):
        esperadas = sorted(n for n in dev if dev[n] in pozos)
        with np.load(SALIDA / f"pliegue{i}.npz") as z:
            assert z["nombres"].tolist() == esperadas
    ep = config["config"][0]
    ajuste = sorted(dev)
    normalizacion(ajuste, reducidos)
    for a in REDES:
        if not (SALIDA / f"final_{a}_{ep}.pt").exists():
            entrenar(a, 45, ajuste, nativos, reducidos, [ep], "final")


def prueba_final(dev, prueba, nativos, reducidos, config):
    salida = SALIDA / "prueba_placa2.json"
    if salida.exists():
        raise RuntimeError("La evaluación reservada ya tiene un resultado registrado.")
    ep, t, w = config["config"]
    ajuste = sorted(dev)
    ajustar_base_final(dev, nativos, reducidos, config)
    peso = config.get("peso_detalle", 0)
    if peso and not (SALIDA / f"final_{DETALLE}_{EPOCAS_DETALLE}.pt").exists():
        with TemporaryDirectory(dir=SALIDA) as temp:
            entrenar(DETALLE, 145, ajuste, nativos, reducidos, [EPOCAS_DETALLE], "final", ImagenesCorregidas(nativos,temp))
    componentes = [(REDES[0],ep,(1-peso)*(1-w)), (REDES[1],ep,(1-peso)*w)]
    if peso:
        componentes.append((DETALLE,EPOCAS_DETALLE,peso))
    config["modelos_finales"] = []
    for arq, epocas, fraccion in componentes:
        archivo = SALIDA / f"final_{arq}_{epocas}.pt"
        with archivo.open("rb") as f:
            huella = hashlib.file_digest(f,"sha256").hexdigest()
        config["modelos_finales"].append(dict(archivo=archivo.name, epocas=epocas, peso=fraccion, sha256=huella))
    config["fijado_utc"] = datetime.now(timezone.utc).isoformat()
    config["entorno"] = dict(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    guardar(SALIDA / "decision_placa1.json",config)
    nombres = [r["archivo"] for r in prueba]
    nativos.clear()
    reducidos.clear()
    entrenamiento.clear()
    nativos2, reducidos2 = cargar(nombres)
    umbral = config["umbral"]
    corregidas2 = {n: corregir_iluminacion(im) for n,(im,_) in nativos2.items()} if peso else {}
    mezclas, inst = evaluar_mezclas(nombres,(ep,t,w),"final",nativos2,reducidos2,[peso],corregidas2,umbral,
                                    config.get("ponderacion_imagen",False))
    hist = mezclas[peso]
    campos = {}
    for r in prueba:
        campo = (r["placa_id"],r["pozo"],r["x"],r["y"])
        campos[campo] = campos.get(campo, 0) + hist[r["archivo"]]
    # Remuestrear campos enteros, conservando juntas sus imágenes repetidas.
    h_campos = np.stack(list(campos.values()))
    rng = np.random.default_rng(2026)
    muestras = [metricas(h_campos[seleccion].sum(axis=0), umbral)
                for seleccion in rng.integers(len(campos), size=(2000, len(campos)))]
    intervalos = {k: np.quantile([m[k] for m in muestras], [.025,.975]).tolist()
                  for k in ("precision","sensibilidad","iou","dice")}
    tp,fp,fn = map(int,inst)
    resultado = dict(config=config["clave"], imagenes=len(nombres), campos=len(campos),
                     agrupado=metricas(sum(hist.values()), umbral),
                     intervalos_bootstrap_por_campo=intervalos,
                     componentes_iou50=dict(tp=tp,fp=fp,fn=fn,precision=tp/max(tp+fp,1),sensibilidad=tp/max(tp+fn,1)),
                     por_campo=[dict(pozo=k[1], x=k[2], y=k[3], **metricas(h, umbral)) for k,h in campos.items()])
    guardar(salida, resultado)
    print("Prueba reservada", resultado["agrupado"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fase", choices=["cv", "ajuste", "detalle", "final", "continuar", "todo"])
    fase = p.parse_args().fase
    dev, prueba = inicializar()
    if (SALIDA / "prueba_placa2.json").exists():
        raise SystemExit("Evaluación terminada. Para consultar el resultado, abre el notebook o los JSON.")
    nativos, reducidos = cargar(dev)
    print(torch.cuda.get_device_name(), len(dev), "imágenes de desarrollo", flush=True)
    if fase in ("cv", "todo"):
        ejecutar_cv(dev, nativos, reducidos)
        fijar()
    if fase in ("ajuste", "continuar", "todo"):
        ajustar_base_final(dev, nativos, reducidos, leer(SALIDA / "decision_placa1.json"))
    if fase in ("detalle", "continuar", "todo"):
        limite = None
        limite_archivo = SALIDA / "limite_busqueda.tmp"
        if limite_archivo.exists():
            limite = datetime.fromisoformat(limite_archivo.read_text().strip())
            limite_archivo.unlink()
        with TemporaryDirectory(dir=SALIDA) as temp:
            probar_detalle(dev, nativos, reducidos, ImagenesCorregidas(nativos,temp),limite)
    if fase in ("final", "continuar", "todo"):
        probar_ponderacion()
        prueba_final(dev, prueba, nativos, reducidos, leer(SALIDA / "decision_placa1.json"))
