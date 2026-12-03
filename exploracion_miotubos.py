"""Experimentos reproducibles del notebook de sensibilidad y auditoría visual."""

import argparse
import csv
import hashlib
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import experimento_placas as base
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SALIDA = base.RAIZ / "modelos_avanzados" / "exploracion_sensibilidad"
BASE_20 = "ep20_flip1_conv50"
BASE_32 = "ep32_flip1_conv50"
META = .50
MODELOS = ("fcn_atrosa", "red_alta_resolucion")
DETECTOR = "detector_orientado"
ESCALA = .5
PARCHE = 256
LOTE = 8
PASOS = 24
EPOCAS = 16


def bloque(entrada, salida, kernel=3, dilatacion=1, paso=1):
    return nn.Sequential(
        nn.Conv2d(entrada, salida, kernel, stride=paso, dilation=dilatacion,
                  padding=(kernel // 2) * dilatacion, bias=False),
        nn.BatchNorm2d(salida),
        nn.ReLU(inplace=True),
    )


def ampliar(x, referencia):
    return F.interpolate(x, size=referencia.shape[-2:], mode="bilinear", align_corners=False)


class FCNAtrous(nn.Module):
    """Cabeza de convoluciones atrosas paralelas y fusión con detalle temprano."""

    def __init__(self, media, desv, preentrenar):
        super().__init__()
        from torchvision.models import resnet34

        self.encoder = resnet34(weights=None)
        if preentrenar:
            cache = base.RAIZ / ".torch-cuda/checkpoints/resnet34-b627a593.pth"
            self.encoder.load_state_dict(torch.load(cache, weights_only=True, map_location="cpu"))
        del self.encoder.layer4, self.encoder.avgpool, self.encoder.fc
        self.contexto = nn.ModuleList(bloque(256, 32, dilatacion=d) for d in (1, 2, 4))
        self.detalle = bloque(64, 24, kernel=1)
        self.salida = nn.Sequential(bloque(120, 32), nn.Conv2d(32, 1, 1))
        self.register_buffer("offset", (media - torch.tensor([.485, .456, .406])).view(1, 3, 1, 1))
        self.register_buffer("ganancia", (desv / torch.tensor([.229, .224, .225])).view(1, 3, 1, 1))
        self.register_buffer("desv_rgb", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, x):
        e = self.encoder
        rgb = x * self.ganancia + self.offset / self.desv_rgb
        fino = e.relu(e.bn1(e.conv1(rgb)))
        grueso = e.layer3(e.layer2(e.layer1(e.maxpool(fino))))
        contexto = torch.cat([rama(grueso) for rama in self.contexto], dim=1)
        fusion = torch.cat((self.detalle(fino), ampliar(contexto, fino)), dim=1)
        return ampliar(self.salida(fusion), x)


class RedAltaResolucion(nn.Module):
    """Mantiene una rama a media resolución durante todo el procesamiento."""

    def __init__(self):
        super().__init__()
        self.inicio = bloque(1, 24, kernel=5, paso=2)
        self.fina = nn.Sequential(bloque(24, 24), bloque(24, 24, dilatacion=2))
        self.media = nn.Sequential(bloque(24, 32, paso=2), bloque(32, 32, dilatacion=2))
        self.gruesa = nn.Sequential(bloque(32, 48, paso=2), bloque(48, 48, dilatacion=2),
                                    bloque(48, 48, dilatacion=4), bloque(48, 32, kernel=1))
        self.fusion = nn.Sequential(bloque(88, 32), bloque(32, 24), nn.Conv2d(24, 1, 1))

    def forward(self, x):
        inicio = self.inicio(x)
        fino = self.fina(inicio) + inicio
        medio = self.media(fino)
        grueso = self.gruesa(medio)
        return ampliar(self.fusion(torch.cat((fino, ampliar(medio, fino), ampliar(grueso, fino)), dim=1)), x)


class DetectorOrientado(FCNAtrous):
    """Detecta centros a un cuarto de escala y regresa cajas orientadas."""

    def __init__(self, media, desv, preentrenar):
        super().__init__(media, desv, preentrenar)
        self.salida = nn.Sequential(bloque(120, 48), nn.Conv2d(48, 7, 1))
        with torch.no_grad():
            self.salida[-1].bias[0] = -2.19

    def forward(self, x):
        e = self.encoder
        fino = e.relu(e.bn1(e.conv1(x * self.ganancia + self.offset / self.desv_rgb)))
        medio = e.layer1(e.maxpool(fino))
        grueso = e.layer3(e.layer2(medio))
        contexto = torch.cat([rama(grueso) for rama in self.contexto], dim=1)
        detalle = F.avg_pool2d(self.detalle(fino), 2, ceil_mode=True)
        return self.salida(torch.cat((detalle, ampliar(contexto, detalle)), dim=1))


def construir(nombre, media, desv, preentrenar=False):
    if nombre == MODELOS[0]:
        modelo = FCNAtrous(media, desv, preentrenar)
    elif nombre == MODELOS[1]:
        modelo = RedAltaResolucion()
    elif nombre == DETECTOR:
        modelo = DetectorOrientado(media, desv, preentrenar)
    else:
        raise ValueError(nombre)
    return modelo.to(base.DISPOSITIVO, memory_format=torch.channels_last)


def particiones():
    desarrollo, _ = base.inicializar()
    SALIDA.mkdir(exist_ok=True)
    for i, pozos in enumerate(base.POZOS, 1):
        ajuste = sorted(n for n, p in desarrollo.items() if p not in pozos)
        validacion = sorted(set(desarrollo) - set(ajuste))
        with np.load(base.SALIDA / f"pliegue{i}.npz") as z:
            assert z["nombres"].tolist() == validacion
        yield i, ajuste, validacion


def cargar_imagenes(nombres):
    """Leer la imagen siguiente mientras se procesa la actual."""
    iterador = iter(nombres)
    nombre = next(iterador, None)
    if nombre is None:
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        futuro = pool.submit(base.cargar_original, nombre)
        for siguiente in iterador:
            par = futuro.result()
            futuro = pool.submit(base.cargar_original, siguiente)
            yield nombre, par
            nombre = siguiente
        yield nombre, futuro.result()


def datos_ajuste(nombres):
    reducidos = {}
    for nombre, (imagen, real) in cargar_imagenes(nombres):
        im = base.remuestrear(imagen, ESCALA, cv2.INTER_AREA)
        y = cv2.resize(real, im.shape[::-1], interpolation=cv2.INTER_NEAREST)
        reducidos[nombre] = (im, y, np.flatnonzero(y).astype(np.int32))
    base.normalizacion(nombres, reducidos)


def ruta_modelo(i, nombre, prefijo="pliegue"):
    return SALIDA / f"{prefijo}{i}_{nombre}.pt"


def entrenar(i, nombre, prefijo="pliegue"):
    torch.manual_seed(2026 + i)
    rng = np.random.default_rng(2026 + i)
    modelo = construir(nombre, base.MEDIA, base.DESV, preentrenar=True)
    if nombre == MODELOS[0]:
        encoder = list(modelo.encoder.parameters())
        ids = {id(p) for p in encoder}
        grupos = [{"params": encoder, "base_lr": .00018},
                  {"params": [p for p in modelo.parameters() if id(p) not in ids], "base_lr": .001}]
    else:
        grupos = [{"params": modelo.parameters(), "base_lr": .001}]
    optim = torch.optim.AdamW(grupos, weight_decay=1e-4)
    historial = []
    inicio = time.monotonic()
    for ep in range(1, EPOCAS + 1):
        factor = .2 + .8 * (1 + math.cos(math.pi * (ep - 1) / (EPOCAS - 1))) / 2
        for grupo in optim.param_groups:
            grupo["lr"] = factor * grupo["base_lr"]
        perdidas = []
        for _ in range(PASOS):
            x, y = base.lote_parches(rng, True, tamano=PARCHE, tamano_lote=LOTE, fotometria=True)
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                salida = modelo(x.contiguous(memory_format=torch.channels_last))
            loss = base.perdida(salida.float(), y, True)
            loss.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 5)
            optim.step()
            perdidas.append(loss.detach())
        historial.append(float(torch.stack(perdidas).mean()))
        if ep in (1, 4, 8, 12, EPOCAS):
            print(i, nombre, ep, round(historial[-1], 4), round(time.monotonic()-inicio), "s", flush=True)
    checkpoint = ruta_modelo(i, nombre, prefijo)
    temporal = checkpoint.with_suffix(".pt.tmp")
    torch.save(dict(estado=modelo.state_dict(), media=base.MEDIA, desv=base.DESV, perdida=historial,
                    epocas=EPOCAS, pasos=PASOS, semilla=2026+i), temporal)
    temporal.replace(checkpoint)


def restaurar(i, nombre, prefijo="pliegue"):
    ck = torch.load(ruta_modelo(i, nombre, prefijo), weights_only=True, map_location="cpu")
    base.MEDIA, base.DESV = ck["media"], ck["desv"]
    modelo = construir(nombre, base.MEDIA, base.DESV)
    modelo.load_state_dict(ck["estado"])
    return modelo.eval()


def a_bins(prob):
    return np.minimum(prob * 256, 255).astype(np.uint8)


@torch.inference_mode()
def predicciones(modelo, im):
    reducida = base.remuestrear(im, ESCALA, cv2.INTER_AREA)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        directa = base.predecir(modelo, reducida)
        simetrica = base.predecir(modelo, np.fliplr(reducida).copy())[:, ::-1]
    return a_bins(cv2.resize(.5*(directa+simetrica), im.shape[::-1], interpolation=cv2.INTER_LINEAR))


def guardar_npz(ruta, **arrays):
    temporal = ruta.with_suffix(".tmp.npz")
    np.savez_compressed(temporal, **arrays)
    temporal.replace(ruta)


def evaluar_modelo(modelo, nombres):
    h = []
    for _, (im, real) in cargar_imagenes(nombres):
        h.append(base.conteos_pixeles(predicciones(modelo, im), real))
    return np.stack(h)


def ejecutar_modelos():
    for i, ajuste, validacion in particiones():
        pendientes = [n for n in MODELOS if not ruta_modelo(i, n).exists()]
        if pendientes:
            datos_ajuste(ajuste)
            for nombre in pendientes:
                entrenar(i, nombre)
            base.entrenamiento.clear()
        for nombre in MODELOS:
            salida = ruta_modelo(i, nombre).with_suffix(".npz")
            if salida.exists():
                continue
            modelo = restaurar(i, nombre)
            h = evaluar_modelo(modelo, validacion)
            guardar_npz(salida, nombres=np.array(validacion), hist=h)
            print(i, nombre, len(h), "imágenes evaluadas", flush=True)
            del modelo
            torch.cuda.empty_cache()


def separar_calibracion(nombres, metadatos):
    """Reservar por pozo alrededor de un cuarto de sus campos, con una regla fija."""
    grupos = {}
    for nombre in nombres:
        r = metadatos[nombre]
        grupos.setdefault(r["pozo"], {}).setdefault((r["x"], r["y"]), []).append(nombre)
    elegidos = set()
    for pozo, campos in grupos.items():
        orden = sorted(campos, key=lambda campo: hashlib.sha256(f"2026/{pozo}/{campo}".encode()).digest())
        cantidad = min(len(orden)-1, max(1, round(len(orden)*.25)))
        for campo in orden[:cantidad]:
            elegidos.update(campos[campo])
    return sorted(set(nombres) - elegidos), sorted(elegidos)


def ejecutar_anidado():
    metadatos = {r["archivo"]: r for r in base.leer(base.RAIZ / "data/reserva_por_placa.json")
                 ["desarrollo_elegible_placa_1"]}
    pruebas, metricas = [], []
    for i, ajuste, externo in particiones():
        ajuste, calibracion = separar_calibracion(ajuste, metadatos)
        assert set(ajuste).isdisjoint(calibracion) and set(ajuste + calibracion).isdisjoint(externo)
        assert {metadatos[n]["pozo"] for n in ajuste + calibracion}.isdisjoint(
            metadatos[n]["pozo"] for n in externo)
        pendientes = [n for n in MODELOS if not ruta_modelo(i, n, "anidado").exists()]
        if pendientes:
            datos_ajuste(ajuste)
            for nombre in pendientes:
                entrenar(i, nombre, "anidado")
            base.entrenamiento.clear()
        resultados = {}
        for nombre in MODELOS:
            salida = ruta_modelo(i, nombre, "anidado").with_suffix(".npz")
            if not salida.exists():
                modelo = restaurar(i, nombre, "anidado")
                h = evaluar_modelo(modelo, calibracion)
                guardar_npz(salida, nombres=np.array(calibracion), hist=h)
                del modelo
            with np.load(salida) as z:
                assert z["nombres"].tolist() == calibracion
                resultados[nombre] = punto(z["hist"].sum(axis=0))
        elegido = max(resultados, key=lambda k: (resultados[k]["precision"], resultados[k]["ap"]))
        umbral = resultados[elegido]["umbral"]
        ruta = SALIDA / f"anidado{i}_externo.npz"
        if not ruta.exists():
            modelo = restaurar(i, elegido, "anidado")
            h = evaluar_modelo(modelo, externo)
            guardar_npz(ruta, nombres=np.array(externo), hist=h, modelo=np.array(elegido))
            del modelo
        with np.load(ruta) as z:
            assert z["nombres"].tolist() == externo and z["modelo"].item() == elegido
            h = z["hist"].sum(axis=0)
        m = base.metricas(h, umbral)
        pruebas.append([m["tp"], m["fp"], m["fn"]])
        metricas.append(dict(pliegue=i, ajuste=len(ajuste), calibracion=len(calibracion),
                             externo=len(externo), elegido=elegido, candidatos=resultados, prueba=m))
        print("selección anidada", i, elegido, "umbral", umbral, "externo", m, flush=True)
    tp, fp, fn = map(int, np.sum(pruebas, axis=0))
    agregado = dict(tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp, 1), sensibilidad=tp/max(tp+fn, 1),
                    dice=2*tp/max(2*tp+fp+fn, 1), iou=tp/max(tp+fp+fn, 1))
    base.guardar(SALIDA / "seleccion_anidada.json", dict(pliegues=metricas, agregado=agregado))


def cajas_coco(nombres):
    coco = base.leer(base.DATOS / "coco/annotations.json")
    imagenes = {im["id"]: im["file_name"] for im in coco["images"] if im["file_name"] in nombres}
    cajas = {n: [] for n in nombres}
    for fila in coco["annotations"]:
        if fila["image_id"] not in imagenes:
            continue
        contorno = np.asarray(fila["segmentation"][0], dtype=np.float32).reshape(4, 2) * ESCALA
        centro, (w, h), angulo = cv2.minAreaRect(contorno)
        if h > w:
            w, h, angulo = h, w, angulo+90
        if h > 0:
            cajas[imagenes[fila["image_id"]]].append((*centro, w, h, math.radians(angulo)))
    return [np.asarray(cajas[n], dtype=np.float32).reshape(-1, 5) for n in nombres]


def lote_detector(rng, cajas):
    lado, lote, reduccion = 320, 6, 4
    x = np.empty((lote, 1, lado, lado), np.float32)
    y = np.zeros((lote, 7, lado//reduccion, lado//reduccion), np.float32)
    for i, j in enumerate(rng.integers(len(cajas), size=lote)):
        im = base.entrenamiento[j][0]
        visibles = cajas[j].copy()
        maximo = np.array(im.shape[::-1]) - lado
        if visibles.size and i % 4:
            centro = visibles[rng.integers(len(visibles)), :2]
            origen = np.clip(centro.astype(int) - rng.integers(lado//4, 3*lado//4, size=2), 0, maximo)
        else:
            origen = rng.integers(maximo+1)
        izq, arriba = origen
        parche = im[arriba:arriba+lado, izq:izq+lado]
        visibles[:, :2] -= origen
        for eje, voltear in enumerate(rng.random(2) < .5):
            if voltear:
                parche = np.flip(parche, axis=1-eje)
                visibles[:, eje] = (lado-1) - visibles[:, eje]
                visibles[:, 4] *= -1
        x[i, 0] = base.normalizar(parche) * rng.uniform(.82, 1.18) + rng.uniform(-.25, .25)
        for cx, cy, ancho, alto, angulo in visibles:
            if not (0 <= cx < lado and 0 <= cy < lado):
                continue
            gx, gy = cx/reduccion, cy/reduccion
            ix, iy = int(gx), int(gy)
            radio = max(1, min(4, round(alto/(3*reduccion))))
            x0, y0 = max(0, ix-radio), max(0, iy-radio)
            x1, y1 = min(y.shape[-1], ix+radio+1), min(y.shape[-2], iy+radio+1)
            distancia = ((np.arange(y0, y1)-iy)**2)[:, None] + (np.arange(x0, x1)-ix)**2
            gauss = np.exp(-distancia / (2*max(.7, radio/2)**2))
            roi = y[i, 0, y0:y1, x0:x1]
            np.maximum(roi, gauss, out=roi)
            y[i, 1:, iy, ix] = (gx-ix, gy-iy, math.log(ancho/32), math.log(alto/16),
                                 math.sin(2*angulo), math.cos(2*angulo))
    return torch.from_numpy(x).to(base.DISPOSITIVO), torch.from_numpy(y).to(base.DISPOSITIVO)


def perdida_detector(salida, y):
    centro = y[:, :1]
    positivos = centro == 1
    prob = salida[:, :1].sigmoid()
    peso = torch.where(positivos, (1-prob).square(), prob.square() * (1-centro).pow(4))
    focal = F.binary_cross_entropy_with_logits(salida[:, :1], positivos.float(), reduction="none")
    cantidad = positivos.sum().clamp_min(1)
    error = F.smooth_l1_loss(salida[:, 1:], y[:, 1:], reduction="none")
    return ((focal*peso).sum() + (error*positivos).sum()) / cantidad


def entrenar_detector(i, nombres, destino=None):
    torch.manual_seed(2126+i)
    rng = np.random.default_rng(2126+i)
    datos_ajuste(nombres)
    cajas = cajas_coco(nombres)
    modelo = construir(DETECTOR, base.MEDIA, base.DESV, preentrenar=True)
    encoder = list(modelo.encoder.parameters())
    ids = {id(p) for p in encoder}
    optim = torch.optim.AdamW([{"params": encoder, "lr": .00018},
                              {"params": [p for p in modelo.parameters() if id(p) not in ids], "lr": .001}],
                              weight_decay=1e-4)
    total = 600
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=total, eta_min=.00003)
    for paso in range(1, total+1):
        x, y = lote_detector(rng, cajas)
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            salida = modelo(x.contiguous(memory_format=torch.channels_last))
        loss = perdida_detector(salida.float(), y)
        loss.backward()
        nn.utils.clip_grad_norm_(modelo.parameters(), 5)
        optim.step()
        scheduler.step()
        if paso % 150 == 0:
            print(i, DETECTOR, paso, round(float(loss.detach()), 4), flush=True)
    base.entrenamiento.clear()
    ruta = destino if destino is not None else ruta_modelo(i, DETECTOR)
    temporario = ruta.with_suffix(".pt.tmp")
    torch.save(dict(estado=modelo.state_dict(), media=base.MEDIA, desv=base.DESV,
                    pasos=total, semilla=2126+i), temporario)
    temporario.replace(ruta)


@torch.inference_mode()
def raster_detector(modelo, im):
    plano = base.remuestrear(im, ESCALA, cv2.INTER_AREA)
    x = torch.from_numpy(base.normalizar(plano))[None, None].to(base.DISPOSITIVO)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        salida = modelo(x.contiguous(memory_format=torch.channels_last)).float()
    centro = salida[:, 0:1].sigmoid()
    centro = centro.masked_fill(centro != F.max_pool2d(centro, 5, stride=1, padding=2), 0)
    scores, indices = torch.topk(centro.flatten(), k=min(160, centro.numel()))
    iy = indices // centro.shape[-1]
    ix = indices % centro.shape[-1]
    params = torch.stack((scores, ix.float(), iy.float(), *salida[0, 1:, iy, ix])).T.cpu().numpy()
    idx = np.zeros(im.shape, np.uint8)
    cajas, confianzas = [], []
    for score, ix, iy, dx, dy, logw, logh, seno, coseno in params:
        if score < .025:
            break
        x = (ix+np.clip(dx, 0, 1))*4/ESCALA
        y = (iy+np.clip(dy, 0, 1))*4/ESCALA
        w = 32*math.exp(np.clip(logw, -2, 3))/ESCALA
        h = 16*math.exp(np.clip(logh, -2, 3))/ESCALA
        angulo = math.degrees(math.atan2(seno, coseno))/2
        cajas.append(((float(x), float(y)), (w, h), angulo))
        confianzas.append(float(score))
    if not cajas:
        return idx
    seleccion = cv2.dnn.NMSBoxesRotated(cajas, confianzas, score_threshold=.024, nms_threshold=.4)
    # Pintar menor a mayor confianza para que cada píxel conserve el máximo solapado.
    for j in sorted(np.asarray(seleccion, dtype=int).reshape(-1), key=confianzas.__getitem__):
        contorno = cv2.boxPoints(cajas[j]).round().astype(np.int32)
        cv2.fillConvexPoly(idx, contorno, min(255, int(256*confianzas[j])))
    return idx


@torch.inference_mode()
def probabilidad_ensamble(redes, im):
    forma = im.shape
    prob = np.zeros(forma, np.float32)
    for (modelo, media, desv), escala in zip(redes, (.5, .7)):
        base.MEDIA, base.DESV = media, desv
        reducida = base.remuestrear(im, escala, cv2.INTER_AREA)
        prob += .5 * base.vista_elegida(modelo, reducida, forma, True)
    return prob


def cargar_ensamble(i, ep):
    redes = []
    for nombre in base.REDES:
        modelo = base.restaurar(nombre, ep, f"pliegue{i}")
        redes.append((modelo, base.MEDIA, base.DESV))
    return redes


def cerrar_brechas(idx):
    """Elevar parcialmente la puntuación donde el cierre conecta regiones cercanas."""
    reducido = base.remuestrear(idx, .5, cv2.INTER_AREA)
    huella = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cerrado = cv2.morphologyEx(reducido, cv2.MORPH_CLOSE, huella)
    incremento = cv2.resize(cerrado - reducido, idx.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return cv2.add(idx, incremento // 2)


def cierre_direccional(reducido):
    """Cerrar huecos de hasta unos 40 píxeles originales en cuatro direcciones."""
    mejor = reducido.copy()
    for fin in ((20, 10), (20, 20), (10, 20), (0, 20)):
        huella = np.zeros((21, 21), dtype=np.uint8)
        cv2.line(huella, (20-fin[0], 20-fin[1]), fin, 1, thickness=1)
        cerrado = cv2.morphologyEx(reducido, cv2.MORPH_CLOSE, huella)
        np.maximum(mejor, cerrado, out=mejor)
    return cv2.add(reducido, (mejor-reducido) // 2)


def rectificar(reducido, ensanchar=0.0):
    """Ajustar rectángulos orientados con soporte alargado en el mapa de puntuaciones."""
    salida = reducido.copy()
    for umbral in (144, 176):
        _, etiquetas, stats, _ = cv2.connectedComponentsWithStats(
            (reducido >= umbral).astype(np.uint8), connectivity=8)
        for j, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if area < 60 or max(w, h) < 20:
                continue
            ventana = np.s_[y:y+h, x:x+w]
            componente = etiquetas[ventana] == j
            puntos = cv2.findNonZero(componente.astype(np.uint8))
            (cx, cy), (ancho, alto), angulo = cv2.minAreaRect(puntos)
            corto, largo = sorted((ancho, alto))
            if corto < 3 or largo/corto < 2.5 or area/(ancho*alto) < .28:
                continue
            ancho += corto * ensanchar
            alto += corto * ensanchar
            caja = cv2.boxPoints(((cx+x, cy+y), (ancho, alto), angulo)).round().astype(np.int32)
            margen = math.ceil(corto*ensanchar/2) + 2
            izq, arriba = max(x-margen, 0), max(y-margen, 0)
            derecha, abajo = min(x+w+margen, salida.shape[1]), min(y+h+margen, salida.shape[0])
            roi = salida[arriba:abajo, izq:derecha]
            forma = np.zeros_like(roi)
            cv2.fillConvexPoly(forma, caja - np.array([izq, arriba], np.int32), 1)
            fuerza = min(umbral+24, int(np.percentile(reducido[ventana][componente], 75)))
            cv2.max(roi, forma * fuerza, roi)
    return salida


def subir_incremento(idx, reducido, modificado):
    incremento = cv2.resize(modificado-reducido, idx.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return cv2.add(idx, incremento)


def atributo(cuentas, nombre, selector, pred):
    n = int(np.count_nonzero(selector))
    cuentas[nombre] = [int(np.count_nonzero(pred[selector])), n]


def medir_imagen(im, real, idx, umbral):
    pred, real = idx >= umbral, real != 0
    tp = pred & real
    fn = real & ~pred
    fp = pred & ~real
    mapa = cv2.distanceTransform(real.astype(np.uint8), cv2.DIST_L2, 5)
    cuentas = {}
    atributo(cuentas, "borde_0_2", (mapa > 0) & (mapa <= 2), pred)
    atributo(cuentas, "borde_2_6", (mapa > 2) & (mapa <= 6), pred)
    atributo(cuentas, "interior_mayor_6", mapa > 6, pred)
    distancia_pred = cv2.distanceTransform((~pred).astype(np.uint8), cv2.DIST_L2, 5)
    for etiqueta, cerca in (("hasta_4", distancia_pred <= 4),
                            ("de_4_a_16", (distancia_pred > 4) & (distancia_pred <= 16)),
                            ("mas_de_16", distancia_pred > 16)):
        cuentas[f"fn_{etiqueta}"] = [int(np.count_nonzero(fn & cerca)), int(np.count_nonzero(fn))]
    mini = base.remuestrear(im, .125, cv2.INTER_AREA).astype(np.float32)
    nivel = cv2.resize(cv2.GaussianBlur(mini, (0, 0), 6), im.shape[::-1], interpolation=cv2.INTER_LINEAR)
    contraste = im - nivel
    atributo(cuentas, "oscuro", real & (contraste <= -10), pred)
    atributo(cuentas, "contraste_bajo", real & (np.abs(contraste) < 10), pred)
    atributo(cuentas, "claro", real & (contraste >= 10), pred)
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(real.astype(np.uint8), connectivity=8)
    cubiertos = np.bincount(etiquetas[tp], minlength=n)
    componentes = []
    for j, (x, y, ancho, alto, area) in enumerate(stats[1:], 1):
        componentes.append(dict(x=int(x), y=int(y), ancho=int(ancho), alto=int(alto), area=int(area),
                                tp=int(cubiertos[j]), cobertura=float(cubiertos[j]/area)))
    hist = base.conteos_pixeles(idx, real.astype(np.uint8))
    m = base.metricas(hist, umbral/256)
    return dict(**m, estratos=cuentas, componentes=componentes, contraste_fg=float(
        np.median(contraste[real])) if real.any() else None), (tp, fn, fp)


def miniatura(im, forma):
    alto, ancho = forma
    return cv2.resize(im, (ancho, alto), interpolation=cv2.INTER_AREA)


def panel(im, tp, fn, fp, ancho):
    forma = (round(im.shape[0]*ancho/im.shape[1]), ancho)
    gris = miniatura(im, forma)
    original = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)
    color = original.copy()
    for region, tono in ((tp, (60, 220, 30)), (fn, (30, 55, 245)), (fp, (255, 175, 45))):
        cubierta = miniatura(region.astype(np.uint8) * 255, forma) > 28
        color[cubierta] = (.38*color[cubierta] + .62*np.asarray(tono)).astype(np.uint8)
    return np.concatenate((original, color), axis=1)


def recorte_fn(im, errores, componentes):
    mayor = max(componentes, key=lambda r: r["area"]-r["tp"], default=None)
    if mayor is None or mayor["area"] == mayor["tp"]:
        return None
    x = mayor["x"] + mayor["ancho"]//2
    y = mayor["y"] + mayor["alto"]//2
    externo = max(150, min(360, max(mayor["ancho"], mayor["alto"]) // 2 + 20))
    ventana = np.s_[max(y-externo, 0):y+externo, max(x-externo, 0):x+externo]
    return panel(im[ventana], *(m[ventana] for m in errores), 400)


def escribir_imagen(ruta, im):
    if not cv2.imwrite(str(ruta), im, [cv2.IMWRITE_JPEG_QUALITY, 87]):
        raise OSError(f"No se pudo escribir {ruta}")


def ejecutar_auditoria():
    with np.load(base.SALIDA / "pliegue1.npz") as z:
        referencia = z[BASE_32].sum(axis=0)
    for i in (2, 3):
        with np.load(base.SALIDA / f"pliegue{i}.npz") as z:
            referencia += z[BASE_32].sum(axis=0)
    umbral = round(256*punto(referencia)["umbral"])
    carpeta = SALIDA / "imagenes"
    carpeta.mkdir(parents=True, exist_ok=True)
    metadatos = {r["archivo"]: r for r in base.leer(base.RAIZ / "data/reserva_por_placa.json")
                 ["desarrollo_elegible_placa_1"]}
    for i, _, validacion in particiones():
        salida = SALIDA / f"pliegue{i}_auditoria.npz"
        ruta_detalle = SALIDA / f"pliegue{i}_imagenes.json"
        if salida.exists() and ruta_detalle.exists():
            continue
        redes = cargar_ensamble(i, 32)
        nuevos = []
        for nombre in MODELOS:
            nuevos.append((nombre, restaurar(i, nombre), base.MEDIA, base.DESV))
        detalle, hist = [], {}
        for j, (archivo, (im, real)) in enumerate(cargar_imagenes(validacion), 1):
            idx = a_bins(probabilidad_ensamble(redes, im))
            opciones = {"referencia_recalculada": idx, "cierre_suave": cerrar_brechas(idx)}
            for nombre, modelo, media, desv in nuevos:
                base.MEDIA, base.DESV = media, desv
                nueva = predicciones(modelo, im)
                opciones[f"ensamble_{nombre}"] = cv2.addWeighted(idx, .75, nueva, .25, 0)
                if nombre == MODELOS[0]:
                    fcn = nueva
            opciones["ensamble_dos"] = cv2.addWeighted(opciones[f"ensamble_{MODELOS[1]}"], .8, fcn, .2, 0)
            for k, scores in opciones.items():
                hist.setdefault(k, []).append(base.conteos_pixeles(scores, real))
            m, errores = medir_imagen(im, real, idx, umbral)
            clave = f"{i}-{j:03d}"
            escribir_imagen(carpeta / f"{clave}.jpg", panel(im, *errores, 550))
            recorte = recorte_fn(im, errores, m["componentes"])
            if recorte is not None:
                escribir_imagen(carpeta / f"{clave}_fn.jpg", recorte)
            registro = metadatos[archivo]
            detalle.append(dict(imagen=archivo, pozo=registro["pozo"], campo=[registro["x"], registro["y"]],
                                pliegue=i, panel=clave, recorte_fn=recorte is not None, **m))
            if j % 10 == 0 or j == len(validacion):
                print("auditoría", i, f"{j}/{len(validacion)}", flush=True)
        guardar_npz(salida, nombres=np.array(validacion), **{k: np.stack(v) for k, v in hist.items()})
        base.guardar(ruta_detalle, detalle)
        del redes, nuevos, modelo
        torch.cuda.empty_cache()
    exportar_auditoria()


def ejecutar_promedio_checkpoints():
    """Comparar el promedio de épocas y dos ajustes guiados por la auditoría visual."""
    for i, ajuste, validacion in particiones():
        ruta = SALIDA / f"pliegue{i}_promedio_checkpoints.npz"
        if ruta.exists():
            continue
        if not ruta_modelo(i, DETECTOR).exists():
            entrenar_detector(i, ajuste)
        temprano, tardio = [cargar_ensamble(i, ep) for ep in (20, 32)]
        detector = restaurar(i, DETECTOR)
        media_detector, desv_detector = base.MEDIA, base.DESV
        hist = {}
        for j, (_, (im, real)) in enumerate(cargar_imagenes(validacion), 1):
            tarde = probabilidad_ensamble(tardio, im)
            media = a_bins(.5 * (tarde + probabilidad_ensamble(temprano, im)))
            idx = a_bins(tarde)
            reducido = base.remuestrear(idx, .5, cv2.INTER_AREA)
            direccional = cierre_direccional(reducido)
            base.MEDIA, base.DESV = media_detector, desv_detector
            cajas = raster_detector(detector, im)
            opciones = {
                "promedio_checkpoints": media,
                "cierre_direccional": subir_incremento(idx, reducido, direccional),
                "cajas_orientadas": subir_incremento(idx, reducido, rectificar(reducido)),
                "cajas_con_cierre": subir_incremento(idx, reducido, rectificar(direccional, ensanchar=.2)),
                DETECTOR: cajas,
                "ensamble_detector": cv2.addWeighted(media, .8, cajas, .2, 0),
            }
            for k, scores in opciones.items():
                hist.setdefault(k, []).append(base.conteos_pixeles(scores, real))
            if j % 20 == 0 or j == len(validacion):
                print("promedio de checkpoints", i, f"{j}/{len(validacion)}", flush=True)
        guardar_npz(ruta, nombres=np.array(validacion), **{k: np.stack(v) for k, v in hist.items()})
        del temprano, tardio, detector
        torch.cuda.empty_cache()


def exportar_auditoria():
    filas = [r for i in (1, 2, 3) for r in base.leer(SALIDA / f"pliegue{i}_imagenes.json")]
    with (SALIDA / "por_imagen.csv").open("w", newline="", encoding="utf-8-sig") as salida:
        columnas = ("imagen", "pozo", "campo", "pliegue", "panel", "precision", "sensibilidad", "iou",
                    "dice", "ap", "tp", "fp", "fn", "contraste_fg")
        writer = csv.DictWriter(salida, fieldnames=columnas, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(filas)
    with (SALIDA / "por_componente.csv").open("w", newline="", encoding="utf-8-sig") as salida:
        columnas = ("imagen", "pozo", "panel", "x", "y", "ancho", "alto", "area", "tp", "cobertura")
        writer = csv.DictWriter(salida, fieldnames=columnas)
        writer.writeheader()
        for fila in filas:
            for c in fila["componentes"]:
                writer.writerow(dict(imagen=fila["imagen"], pozo=fila["pozo"], panel=fila["panel"], **c))
    totales = {k: np.sum([r["estratos"][k] for r in filas], axis=0).tolist() for k in filas[0]["estratos"]}
    grupos = {}
    for fila in filas:
        for c in fila["componentes"]:
            if c["area"] < 100:
                k = "menos_100"
            elif c["area"] < 1000:
                k = "100_a_999"
            else:
                k = "1000_o_mas"
            grupos.setdefault(k, []).append(c)
    resumen = dict(imagenes=len(filas), estratos=totales, tamano_componentes={
        k: dict(n=len(v), sin_solape=sum(c["tp"] == 0 for c in v),
                tp=sum(c["tp"] for c in v), superficie=sum(c["area"] for c in v)) for k, v in grupos.items()
    })
    resumen["vacias"] = dict(total=sum(r["tp"]+r["fn"] == 0 for r in filas),
                             con_fp=sum(r["tp"]+r["fn"] == 0 and r["fp"] > 0 for r in filas))
    base.guardar(SALIDA / "resumen_auditoria.json", resumen)


def curvas(h):
    pred, tp = h[:, ::-1].cumsum(axis=1)
    sensibilidad = tp / max(tp[-1], 1)
    precision = tp / np.maximum(pred, 1)
    dice = 2 * tp / np.maximum(pred + tp[-1], 1)
    return precision, sensibilidad, dice


def punto(h, objetivo=META, piso_precision=None, piso_dice=None):
    precision, sensibilidad, dice = curvas(h)
    if piso_precision is None:
        candidatos = np.flatnonzero(sensibilidad >= objetivo)
        i = max(candidatos, key=lambda j: (precision[j], dice[j], sensibilidad[j]))
    else:
        candidatos = np.flatnonzero((precision >= piso_precision) & (dice >= piso_dice))
        if not candidatos.size:
            return None
        i = max(candidatos, key=lambda j: (sensibilidad[j], precision[j], dice[j]))
    return base.metricas(h, (255-int(i))/256)


def comprimir_confianza(h, fuerza):
    """Atenuar la variación de puntuaciones entre imágenes con confianza alta."""
    ajustado = np.zeros_like(h)
    bins = np.arange(256)
    for indice, (cuentas, positivos) in enumerate(h):
        objetivo = max(1, math.ceil(cuentas.sum()*.0025))
        orden = cuentas[::-1]
        pesos = np.minimum(orden, np.maximum(objetivo-(orden.cumsum()-orden), 0))
        confianza = (pesos @ bins[::-1]) / objetivo
        # Limitar el desplazamiento. La referencia de 224 mantiene fijas imágenes de confianza intermedia.
        desplazamiento = round(np.clip((224-confianza)*fuerza, -12, 12)) if confianza >= 192 else 0
        destino = np.clip(bins + desplazamiento, 0, 255)
        np.add.at(ajustado[indice, 0], destino, cuentas)
        np.add.at(ajustado[indice, 1], destino, positivos)
    return ajustado


def leer_hist():
    opciones = {}
    for i in (1, 2, 3):
        with np.load(base.SALIDA / f"pliegue{i}.npz") as z:
            nombres = z["nombres"].tolist()
            for k in z.files:
                if k != "nombres":
                    opciones.setdefault(k, {})[i] = z[k].copy()
        archivos = {
            "nativa_25": (base.SALIDA / f"pliegue{i}_nativa_{BASE_20}.npz", "0.25"),
            "nativa_50": (base.SALIDA / f"pliegue{i}_nativa_{BASE_20}.npz", "0.5"),
            "ponderado": (base.SALIDA / f"pliegue{i}_ponderado.npz", "hist"),
        }
        archivos.update({modelo: (ruta_modelo(i, modelo).with_suffix(".npz"), "hist") for modelo in MODELOS})
        for k, (archivo, entrada) in archivos.items():
            if archivo.exists():
                with np.load(archivo) as z:
                    assert z["nombres"].tolist() == nombres
                    opciones.setdefault(k, {})[i] = z[entrada].copy()
        for etiqueta in ("auditoria", "promedio_checkpoints"):
            archivo = SALIDA / f"pliegue{i}_{etiqueta}.npz"
            if archivo.exists():
                with np.load(archivo) as z:
                    assert z["nombres"].tolist() == nombres
                    for k in z.files:
                        if k != "nombres":
                            opciones.setdefault(k, {})[i] = z[k].copy()
    completos = {k: h for k, h in opciones.items() if len(h) == 3}
    for fuerza in (.25, .50):
        completos[f"ajuste_confianza_{int(100*fuerza)}"] = {
            i: comprimir_confianza(h, fuerza) for i, h in completos[BASE_32].items()}
    return completos


def resumir():
    SALIDA.mkdir(exist_ok=True)
    hist = leer_hist()
    referencia = punto(sum(a.sum(axis=0) for a in hist[BASE_32].values()))
    precision = referencia["precision"] - .03
    dice = referencia["dice"] - .02
    resultados = {}
    for k, h in hist.items():
        plegados = {i: a.sum(axis=0) for i, a in h.items()}
        agrupado = sum(plegados.values())
        at50 = punto(agrupado)
        pasados = []
        for i, a in plegados.items():
            calibracion = punto(agrupado - a)
            pasados.append(base.metricas(a, calibracion["umbral"]))
        h_transferencia = np.sum([[m["tp"], m["fp"], m["fn"]] for m in pasados], axis=0)
        tp, fp, fn = map(int, h_transferencia)
        resultados[k] = dict(en_50=at50, con_pisos=punto(agrupado, piso_precision=precision, piso_dice=dice),
                             por_pliegue_umbral_comun=[base.metricas(a, at50["umbral"]) for a in plegados.values()],
                             transferencia_umbral=pasados, transferencia_agrupada=dict(
                                 precision=tp/max(tp+fp, 1), sensibilidad=tp/max(tp+fn, 1),
                                 iou=tp/max(tp+fp+fn, 1), dice=2*tp/max(2*tp+fp+fn, 1)))
    huella = hashlib.sha256((base.RAIZ / "data/reserva_por_placa.json").read_bytes()).hexdigest()
    base.guardar(SALIDA / "resultados.json", dict(sha256_reserva=huella, referencia=BASE_32,
                 piso_precision=precision, piso_dice=dice, resultados=resultados))
    return resultados


def comparar_detector():
    """Revisar la predicción orientada en los mismos recortes de la auditoría."""
    resultados = resumir()
    umbral = round(256 * resultados[DETECTOR]["en_50"]["umbral"])
    casos = ("1-047", "2-043", "3-024")
    for i, _, _ in particiones():
        fila = next(r for r in base.leer(SALIDA / f"pliegue{i}_imagenes.json") if r["panel"] == casos[i-1])
        modelo = restaurar(i, DETECTOR)
        im, real = base.cargar_original(fila["imagen"])
        idx = raster_detector(modelo, im)
        m, errores = medir_imagen(im, real, idx, umbral)
        recorte = recorte_fn(im, errores, fila["componentes"])
        if recorte is not None:
            escribir_imagen(SALIDA / "imagenes" / f"{casos[i-1]}_detector.jpg", recorte)
        print(casos[i-1], m["sensibilidad"], m["precision"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fase", choices=("modelos", "auditoria", "anidado", "checkpoints", "muestras", "resumen"))
    fase = parser.parse_args().fase
    if fase == "modelos":
        ejecutar_modelos()
    if fase == "auditoria":
        ejecutar_auditoria()
    if fase == "anidado":
        ejecutar_anidado()
    if fase == "checkpoints":
        ejecutar_promedio_checkpoints()
    if fase == "muestras":
        comparar_detector()
    for nombre, r in resumir().items():
        print(nombre, r["en_50"], flush=True)
