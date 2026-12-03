"""Continuación de la búsqueda de sensibilidad con validación por pozo."""

import argparse
import csv
import hashlib
import math
import time
from pathlib import Path

import exploracion_miotubos as previo
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

base = previo.base
SALIDA = base.RAIZ / "modelos_avanzados" / "continuacion_sensibilidad"
MANIFIESTO = base.RAIZ / "data/reserva_por_placa.json"
EXCLUSIONES = base.RAIZ / "data/mascaras_en_revision.json"
IDENTIDAD = hashlib.sha256(MANIFIESTO.read_bytes() + EXCLUSIONES.read_bytes()).hexdigest()
VARIANTES = {
    "resnet_fpn": ("resnet", .50, 384, 6, 1200, "dice"),
    "convnext_fpn": ("convnext", .50, 384, 6, 1400, "dice"),
    "resnet_contexto": ("resnet", .40, 448, 6, 1400, "estructura"),
    "convnext_detalle": ("convnext", .68, 384, 6, 1400, "estructura"),
    "resnet_geometria": ("resnet", .50, 384, 6, 1200, "geometria"),
    "convnext_geometria": ("convnext", .50, 384, 6, 1400, "geometria"),
    "resnet_equilibrado": ("resnet", .50, 384, 6, 1500, "equilibrado"),
    "convnext_equilibrado": ("convnext", .50, 384, 6, 1600, "equilibrado"),
    "swin_fpn": ("swin", .50, 384, 4, 1750, "dice"),
    "swin_geometria": ("swin", .50, 384, 4, 1750, "geometria"),
    "swin_equilibrado": ("swin", .50, 384, 4, 1900, "equilibrado"),
}
INICIALES = ("resnet_fpn", "convnext_fpn", "resnet_contexto", "convnext_detalle")
GEOMETRIA = ("resnet_geometria", "convnext_geometria", "swin_geometria")
EQUILIBRADOS = ("resnet_equilibrado", "convnext_equilibrado", "swin_equilibrado")
REF = "ensamble_detector"


class Piramide(nn.Module):
    """Pirámide aditiva con una cabeza de contexto y otra de detalle."""

    def __init__(self, encoder, inicializar, geometria=False):
        super().__init__()
        from torchvision.models import convnext_tiny, resnet34, swin_v2_t

        self.nombre = encoder
        if encoder == "resnet":
            modelo = resnet34(weights=None)
            checkpoint = "resnet34-b627a593.pth"
            canales = (64, 128, 256, 512)
        elif encoder == "convnext":
            modelo = convnext_tiny(weights=None, stochastic_depth_prob=.15)
            checkpoint = "convnext_tiny-983f1562.pth"
            canales = (96, 192, 384, 768)
        elif encoder == "swin":
            modelo = swin_v2_t(weights=None)
            checkpoint = "swin_v2_t-b137f0e2.pth"
            canales = (96, 192, 384, 768)
        else:
            raise ValueError(encoder)
        if inicializar:
            ruta = base.RAIZ / ".torch-cuda/checkpoints" / checkpoint
            modelo.load_state_dict(torch.load(ruta, map_location="cpu", weights_only=True))
        if encoder == "resnet":
            modelo.fc = nn.Identity()
            self.encoder = modelo
        else:
            self.encoder = modelo.features
        ancho = 64
        self.laterales = nn.ModuleList(previo.bloque(c, ancho, kernel=1) for c in canales)
        self.suaves = nn.ModuleList(previo.bloque(ancho, ancho) for _ in range(3))
        self.contexto = nn.ModuleList(previo.bloque(ancho, 24, dilatacion=d) for d in (1, 3, 6))
        self.detalle = previo.bloque(1, 16, kernel=5, paso=2)
        self.fusion = nn.Sequential(previo.bloque(152, 40), nn.Dropout2d(.12), nn.Conv2d(40, 1, 1))
        self.auxiliar = nn.Conv2d(ancho, 1, 1)
        self.geometria = nn.Sequential(previo.bloque(152, 24), nn.Conv2d(24, 3, 1)) if geometria else None
        self.register_buffer("media_rgb", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("desv_rgb", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, x, auxiliar=False):
        rgb = (x - self.media_rgb) / self.desv_rgb
        e = self.encoder
        if self.nombre == "resnet":
            a = e.layer1(e.maxpool(e.relu(e.bn1(e.conv1(rgb)))))
            b = e.layer2(a)
            c = e.layer3(b)
            d = e.layer4(c)
            escalas = (a, b, c, d)
        else:
            escalas = []
            for i, etapa in enumerate(e):
                rgb = etapa(rgb)
                if i % 2:
                    escalas.append(rgb.permute(0, 3, 1, 2) if self.nombre == "swin" else rgb)
        niveles = [proyeccion(z) for z, proyeccion in zip(escalas, self.laterales)]
        z = niveles[-1]
        for lateral, suave in zip(reversed(niveles[:-1]), self.suaves):
            z = suave(lateral + previo.ampliar(z, lateral))
        contexto = torch.cat([rama(niveles[-2]) for rama in self.contexto], dim=1)
        detalle = self.detalle(x)
        fusion = torch.cat((detalle, previo.ampliar(z, detalle), previo.ampliar(contexto, detalle)), dim=1)
        salida = previo.ampliar(self.fusion(fusion), x)
        if not auxiliar:
            return salida
        geo = self.geometria(fusion) if self.geometria is not None else None
        return salida, self.auxiliar(niveles[-2]), geo


def ruta_cache(archivo, escala):
    clave = hashlib.sha256(archivo.encode("utf-8")).hexdigest()[:20]
    carpeta = SALIDA / "cache" / IDENTIDAD[:16] / str(escala)
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta / f"{clave}.npy"


def reducido(archivo, imagen, real, escala):
    ruta = ruta_cache(archivo, escala)
    if ruta.exists():
        par = np.load(ruta, mmap_mode="r", allow_pickle=False)
    else:
        im = base.remuestrear(imagen, escala, cv2.INTER_AREA)
        y = cv2.resize(real, im.shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT)
        par = np.stack((im, y))
        tmp = ruta.with_suffix(".tmp.npy")
        np.save(tmp, par, allow_pickle=False)
        tmp.replace(ruta)
    return par


def muestras_ajuste(nombres, escala):
    pendientes = [n for n in nombres if not ruta_cache(n, escala).exists()]
    for n, (im, real) in previo.cargar_imagenes(pendientes):
        reducido(n, im, real, escala)
    datos = []
    for n in nombres:
        par = np.load(ruta_cache(n, escala), mmap_mode="r", allow_pickle=False)
        detalle = np.flatnonzero(par[1, ::2, ::2]).astype(np.int32)
        datos.append((par, detalle))
    return datos


def grupos_de_ajuste(nombres):
    meta = {r["archivo"]: r for r in base.leer(MANIFIESTO)["desarrollo_elegible_placa_1"]}
    grupos = {}
    for i, nombre in enumerate(nombres):
        r = meta[nombre]
        grupos.setdefault(r["pozo"], {}).setdefault((r["x"], r["y"]), []).append(i)
    return [list(campos.values()) for campos in grupos.values()]


def lote(rng, datos, lado, cantidad, geometria=None, grupos=None):
    x = np.empty((cantidad, 1, lado, lado), np.float32)
    y = np.empty_like(x)
    g = np.empty((cantidad, 3, lado, lado), np.float32) if geometria is not None else None
    indices = rng.integers(len(datos), size=cantidad)
    if grupos is not None:
        for i, destino in enumerate(rng.integers(len(grupos), size=cantidad)):
            pozo = grupos[destino]
            indices[i] = rng.choice(pozo[rng.integers(len(pozo))])
    for i, j in enumerate(indices):
        par, positivos = datos[j]
        alto, ancho = par.shape[-2:]
        ventana_lado = min(alto, ancho, max(16, round(lado*rng.uniform(.72, 1.42)/4)*4)) if grupos else lado
        if i % 4 and positivos.size:
            cy, cx = divmod(int(rng.choice(positivos)), (ancho+1)//2)
            centro = np.array((cy, cx))*2 - rng.integers(ventana_lado//5, 4*ventana_lado//5, size=2)
            arriba, izq = np.clip(centro, 0, (alto-ventana_lado, ancho-ventana_lado))
        else:
            arriba, izq = rng.integers((alto-ventana_lado+1, ancho-ventana_lado+1))
        rot = int(rng.integers(4))
        ventana = np.s_[..., arriba:arriba+ventana_lado, izq:izq+ventana_lado]
        a, b = np.rot90(par[ventana], rot, axes=(1, 2))
        flip = rng.random() < .5
        if flip:
            a, b = a[:, ::-1], b[:, ::-1]
        if g is not None:
            orient = np.rot90(geometria[j][ventana], rot, axes=(1, 2)).astype(np.float32)/255
            orient[1:] = 2*orient[1:]-1
            if rot % 2:
                orient[1:] *= -1
            if flip:
                orient = orient[:, :, ::-1].copy()
                orient[1] *= -1
            g[i] = orient
        if ventana_lado != lado:
            metodo = cv2.INTER_AREA if ventana_lado > lado else cv2.INTER_LINEAR
            a = cv2.resize(a, (lado, lado), interpolation=metodo)
            b = cv2.resize(b, (lado, lado), interpolation=cv2.INTER_NEAREST_EXACT)
        a = a.astype(np.float32)/255
        a = (a-.5)*rng.uniform(.72, 1.28) + .5 + rng.uniform(-.14, .14)
        if rng.random() < .25:
            a = cv2.GaussianBlur(a, (5, 5), rng.uniform(.45, 1.35))
        if rng.random() < .30:
            eje = rng.integers(2)
            rampa = np.linspace(-1, 1, lado, dtype=np.float32)*rng.uniform(-.12, .12)
            a += rampa[:, None] if eje else rampa[None, :]
        x[i, 0], y[i, 0] = a.clip(0, 1), b
    lote_x = torch.as_tensor(x, device=base.DISPOSITIVO)
    lote_y = torch.as_tensor(y, device=base.DISPOSITIVO)
    lote_g = torch.as_tensor(g, device=base.DISPOSITIVO) if g is not None else None
    return lote_x, lote_y, lote_g


def perdida(logit, auxiliar, real, tipo):
    bce = F.binary_cross_entropy_with_logits(logit, real)
    prob = logit.sigmoid()
    inter = (prob*real).sum()
    if tipo in ("dice", "geometria", "equilibrado"):
        solape = (2*inter+1)/(prob.sum()+real.sum()+1)
    else:
        solape = (inter+1)/(inter + .43*(prob.sum()-inter) + .57*(real.sum()-inter) + 1)
    y_reducida = F.adaptive_avg_pool2d(real, auxiliar.shape[-2:])
    aux = F.binary_cross_entropy_with_logits(auxiliar, y_reducida)
    return .48*bce + .42*(1-solape) + .10*aux


def dibujar_geometria(forma, cajas):
    canales = np.zeros((3, *forma), dtype=np.uint8)
    canales[1:] = 128
    for cx, cy, ancho, alto, angulo in cajas:
        c, s = math.cos(angulo), math.sin(angulo)
        rx = abs(c)*ancho/2 + abs(s)*alto/2 + 1
        ry = abs(s)*ancho/2 + abs(c)*alto/2 + 1
        x0, x1 = max(0, math.floor(cx-rx)), min(forma[1], math.ceil(cx+rx)+1)
        y0, y1 = max(0, math.floor(cy-ry)), min(forma[0], math.ceil(cy+ry)+1)
        if x0 >= x1 or y0 >= y1:
            continue
        y, x = np.ogrid[y0:y1, x0:x1]
        u = (x-cx)*c + (y-cy)*s
        v = -(x-cx)*s + (y-cy)*c
        dentro = (np.abs(u) <= ancho/2) & (np.abs(v) <= alto/2)
        centro = np.rint(255*np.exp(-.5*(v/max(.7, alto*.22))**2)*dentro).astype(np.uint8)
        roi = canales[:, y0:y1, x0:x1]
        adoptar = centro > roi[0]
        roi[0, adoptar] = centro[adoptar]
        roi[1, adoptar] = round(127.5*(math.sin(2*angulo)+1))
        roi[2, adoptar] = round(127.5*(math.cos(2*angulo)+1))
    return canales


def cargar_geometria(nombres, datos, escala):
    cajas = previo.cajas_coco(nombres)
    mapas = []
    for nombre, (par, _), caja in zip(nombres, datos, cajas):
        ruta = ruta_cache(nombre, escala).with_suffix(".geo.npy")
        if not ruta.exists():
            local = caja.copy()
            local[:, :4] *= escala/previo.ESCALA
            geometria = dibujar_geometria(par.shape[-2:], local)
            tmp = ruta.with_suffix(".tmp.npy")
            np.save(tmp, geometria, allow_pickle=False)
            tmp.replace(ruta)
        mapas.append(np.load(ruta, mmap_mode="r", allow_pickle=False))
    return mapas


def perdida_geometria(estimacion, real):
    real = F.adaptive_avg_pool2d(real, estimacion.shape[-2:])
    centro = real[:, :1]
    ridge = F.binary_cross_entropy_with_logits(estimacion[:, :1], centro, reduction="none")
    ridge = (ridge*(.25+centro)).mean()
    orient = F.smooth_l1_loss(estimacion[:, 1:].tanh(), real[:, 1:], reduction="none")
    orient = (orient*centro).sum()/(2*centro.sum()+1)
    return ridge + .25*orient


def firma(nombres):
    return hashlib.sha256((IDENTIDAD + "\n" + "\n".join(nombres)).encode()).hexdigest()


def entrenar(variante, nombres, destino, semilla):
    encoder, escala, lado, cantidad, pasos, tipo = VARIANTES[variante]
    huella = firma(nombres)
    progreso = destino.with_suffix(".progreso.pt")
    identidad = (huella, VARIANTES[variante], semilla)
    if destino.exists():
        checkpoint = torch.load(destino, weights_only=True, map_location="cpu")
        if (checkpoint["firma"], tuple(checkpoint["variante"]), checkpoint["semilla"]) != identidad:
            raise ValueError(f"Partición o receta incompatible con {destino}")
        progreso.unlink(missing_ok=True)
        return
    datos = muestras_ajuste(nombres, escala)
    geometria = cargar_geometria(nombres, datos, escala) if tipo == "geometria" else None
    grupos = grupos_de_ajuste(nombres) if tipo == "equilibrado" else None
    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    modelo = Piramide(encoder, inicializar=True, geometria=geometria is not None).to(
        base.DISPOSITIVO, memory_format=torch.channels_last)
    encoder_p = list(modelo.encoder.parameters())
    indice = {id(p) for p in encoder_p}
    optim = torch.optim.AdamW([{"params": encoder_p, "lr": .00015},
                              {"params": [p for p in modelo.parameters() if id(p) not in indice], "lr": .0008}],
                             weight_decay=.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=pasos, eta_min=.00002)
    ema = None
    if grupos is not None:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

        ema = AveragedModel(modelo, multi_avg_fn=get_ema_multi_avg_fn(.94), use_buffers=True)
    hist, promedio = [], []
    paso_inicial = 0
    if progreso.exists():
        ck = torch.load(progreso, map_location="cpu", weights_only=True)
        if ck["identidad"] != identidad or not 0 < ck["paso"] < pasos:
            raise ValueError(f"Progreso incompatible con {destino}")
        modelo.load_state_dict(ck["modelo"])
        optim.load_state_dict(ck["optimizador"])
        scheduler.load_state_dict(ck["calendario"])
        if ema is not None:
            ema.load_state_dict(ck["ema"])
        rng.bit_generator.state = ck["rng_numpy"]
        torch.set_rng_state(ck["rng_torch"])
        torch.cuda.set_rng_state(ck["rng_cuda"], base.DISPOSITIVO)
        paso_inicial, hist = ck["paso"], ck["perdida"]
        del ck
        print(destino.stem, "reanudado desde", paso_inicial, flush=True)
    inicio = time.monotonic()
    for i in range(paso_inicial+1, pasos+1):
        x, y, g = lote(rng, datos, lado, cantidad, geometria, grupos)
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            salida, aux, geo = modelo(x.contiguous(memory_format=torch.channels_last), auxiliar=True)
        loss = perdida(salida.float(), aux.float(), y, tipo)
        if g is not None:
            loss = .85*loss + .15*perdida_geometria(geo.float(), g)
        loss.backward()
        nn.utils.clip_grad_norm_(modelo.parameters(), 5)
        optim.step()
        scheduler.step()
        if ema is not None and i >= pasos-360 and i % 4 == 0:
            ema.update_parameters(modelo)
        promedio.append(loss.detach())
        if i % 100 == 0 or i == pasos:
            hist.append(float(torch.stack(promedio).mean()))
            promedio.clear()
            print(destino.stem, i, round(hist[-1], 4), round(time.monotonic()-inicio), "s", flush=True)
        if i % 200 == 0 and i < pasos:
            temporal = progreso.with_suffix(".tmp")
            torch.save(dict(identidad=identidad, paso=i, perdida=hist, modelo=modelo.state_dict(),
                            optimizador=optim.state_dict(), calendario=scheduler.state_dict(),
                            ema=ema.state_dict() if ema is not None else None,
                            rng_numpy=rng.bit_generator.state, rng_torch=torch.get_rng_state(),
                            rng_cuda=torch.cuda.get_rng_state(base.DISPOSITIVO)), temporal)
            temporal.replace(progreso)
    tmp = destino.with_suffix(".pt.tmp")
    estado = modelo.state_dict() if ema is None else ema.module.state_dict()
    torch.save(dict(estado=estado, firma=huella, perdida=hist,
                    semilla=semilla, variante=VARIANTES[variante]), tmp)
    tmp.replace(destino)
    progreso.unlink(missing_ok=True)
    del modelo
    torch.cuda.empty_cache()


def restaurar(variante, ruta):
    checkpoint = torch.load(ruta, weights_only=True, map_location="cpu")
    receta = VARIANTES[variante]
    modelo = Piramide(receta[0], inicializar=False, geometria=receta[-1]=="geometria")
    modelo.load_state_dict(checkpoint["estado"])
    return modelo.to(base.DISPOSITIVO, memory_format=torch.channels_last).eval()


@torch.inference_mode()
def prediccion(modelo, imagen, escala, simetria):
    plano = base.remuestrear(imagen, escala, cv2.INTER_AREA)
    entrada = torch.as_tensor(plano, device=base.DISPOSITIVO).float()[None, None]/255
    h, w = plano.shape
    entrada = F.pad(entrada, (0, (-w)%32, 0, (-h)%32), mode="replicate")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        directo = modelo(entrada.contiguous(memory_format=torch.channels_last)).float().sigmoid()
        if simetria:
            opuesto = modelo(entrada.flip(-1).contiguous(memory_format=torch.channels_last)).float().sigmoid()
            directo = .5*(directo + opuesto.flip(-1))
    prob = directo[0, 0, :h, :w].cpu().numpy()
    return previo.a_bins(cv2.resize(prob, imagen.shape[::-1], interpolation=cv2.INTER_LINEAR))


def cohortes():
    desarrollo, _ = base.inicializar()
    SALIDA.mkdir(exist_ok=True)
    meta = {r["archivo"]: r for r in base.leer(MANIFIESTO)["desarrollo_elegible_placa_1"]}
    verificar_campos(desarrollo, meta)
    for i, pozos in enumerate(base.POZOS, 1):
        val = sorted(n for n in desarrollo if desarrollo[n] in pozos)
        train = sorted(set(desarrollo) - set(val))
        with np.load(base.SALIDA / f"pliegue{i}.npz") as z:
            if z["nombres"].tolist() != val:
                raise ValueError(f"Los pozos de referencia no coinciden en pliegue {i}")
        yield i, train, val, meta


def verificar_campos(desarrollo, meta):
    campo = {n:(meta[n]["pozo"],meta[n]["x"],meta[n]["y"]) for n in desarrollo}
    inventario = base.RAIZ / "data/inventario_vt.csv"
    campos_hash = {}
    with inventario.open(encoding="utf-8-sig", newline="") as f:
        for fila in csv.DictReader(f):
            n = fila["archivo"]
            if n in campo:
                h = fila["sha256_imagen"]
                if campos_hash.setdefault(h,campo[n]) != campo[n]:
                    raise RuntimeError(f"Copia exacta entre campos de ajuste y evaluación: {n}")
    auditoria = base.leer(base.RAIZ / "data/auditoria_campos.json")
    for fila in auditoria["coincidencias"]:
        a,b = fila["archivo_a"],fila["archivo_b"]
        if a in campo and b in campo and campo[a] != campo[b]:
            raise RuntimeError(f"Se debe agrupar el par de campos repetidos: {a}, {b}")


def evaluar(modelo, nombres, escala, carpeta=None):
    hs = []
    for j, (n, (im, real)) in enumerate(previo.cargar_imagenes(nombres), 1):
        idx = prediccion(modelo, im, escala, True)
        hs.append(base.conteos_pixeles(idx, real))
        if carpeta is not None:
            carpeta.mkdir(parents=True, exist_ok=True)
            ruta = carpeta / f"{hashlib.sha256(n.encode()).hexdigest()[:20]}.png"
            if not cv2.imwrite(str(ruta), idx, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(ruta)
        if j % 20 == 0 or j == len(nombres):
            print("evaluación", j, "/", len(nombres), flush=True)
    return np.stack(hs)


def fase_modelos(variantes):
    for variante in variantes:
        for i, ajuste, validacion, _ in cohortes():
            ruta = SALIDA / f"pliegue{i}_{variante}.pt"
            hist = ruta.with_suffix(".npz")
            if hist.exists():
                continue
            entrenar(variante, ajuste, ruta, 4200+i)
            modelo = restaurar(variante, ruta)
            hs = evaluar(modelo, validacion, VARIANTES[variante][1], SALIDA / f"mapas_{variante}")
            previo.guardar_npz(hist, nombres=np.array(validacion), hist=hs)
            del modelo
            torch.cuda.empty_cache()
            print(variante, i, previo.punto(hs.sum(axis=0)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fase", choices=("modelos",))
    parser.add_argument("variantes", nargs="*", choices=tuple(VARIANTES))
    opciones = parser.parse_args()
    fase_modelos(opciones.variantes or INICIALES)


if __name__ == "__main__":
    main()
