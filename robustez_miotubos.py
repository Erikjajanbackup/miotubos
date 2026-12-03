"""Probar continuidad guiada por textura y penalización suave de islas compactas."""

import math

import calibracion_miotubos as cal
import cv2
import numpy as np

ronda, base, previo = cal.ronda, cal.base, cal.previo
SALIDA = ronda.SALIDA


def filtros(im):
    gris = cal.reducir(im).astype(np.float32)/255
    dx = cv2.Sobel(gris, cv2.CV_32F, 1, 0, ksize=3, scale=.125)
    dy = cv2.Sobel(gris, cv2.CV_32F, 0, 1, ksize=3, scale=.125)
    xx, yy, xy = [cv2.GaussianBlur(g, (0, 0), 3) for g in (dx**2, dy**2, dx*dy)]
    cos_tan = yy-xx
    sin_tan = -2*xy
    norma = np.sqrt(cos_tan**2+sin_tan**2)
    coherencia = norma/(xx+yy+.00005)
    return gris, coherencia, cos_tan/(norma+.000001), sin_tan/(norma+.000001)


def cerrar(idx, textura, radio):
    _, coherencia, cos_tan, sin_tan = textura
    mejora = np.zeros(idx.shape, np.float32)
    for a in np.arange(8)*math.pi/8:
        ancho = round(radio*math.cos(a))
        alto = round(radio*math.sin(a))
        huella = np.zeros((2*radio+1,2*radio+1), np.uint8)
        cv2.line(huella, (radio-ancho,radio-alto), (radio+ancho,radio+alto), 1)
        cierre = cv2.morphologyEx(idx,cv2.MORPH_CLOSE,huella,borderType=cv2.BORDER_REPLICATE)
        cercania = cos_tan*math.cos(2*a)+sin_tan*math.sin(2*a)
        evidencia = np.maximum(cercania,0)*coherencia
        delta = np.minimum(cv2.subtract(cierre,idx), 72)*(.12+.73*evidencia)
        np.maximum(mejora,delta,out=mejora)
    return mejora


def guia(idx, gris):
    p = idx.astype(np.float32)

    def caja(a):
        return cv2.boxFilter(a, cv2.CV_32F, (17,17))

    mu_i, mu_p = caja(gris), caja(p)
    varianza = np.maximum(0,caja(gris**2)-mu_i**2)
    peso = (caja(gris*p)-mu_i*mu_p)/(varianza+.018**2)
    sesgo = mu_p-peso*mu_i
    pred = caja(peso)*gris+caja(sesgo)
    return np.clip(pred-p,-52,52)*.35


def islas(idx):
    mascara = (idx>=136).astype(np.uint8)
    _, etiquetas, stats, _ = cv2.connectedComponentsWithStats(mascara,connectivity=8)
    delta = np.zeros(idx.shape,np.float32)
    for j,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area>500 or area<5:
            continue
        ventana = np.s_[y:y+h,x:x+w]
        roi = etiquetas[ventana]==j
        puntos = cv2.findNonZero(roi.astype(np.uint8))
        _,(a,b),_ = cv2.minAreaRect(puntos)
        elongacion = max(a,b)/max(1,min(a,b))
        if elongacion>2.4:
            continue
        fuerte = np.percentile(idx[ventana][roi], 90)
        fuerza = 20 * np.clip((225-fuerte)/65,0,1) * (.45+.55*(2.4-elongacion)/1.4)
        delta[ventana][roi] = -fuerza
    return delta


def trasladar(idx, delta):
    local = cv2.resize(delta,idx.shape[::-1],interpolation=cv2.INTER_LINEAR)
    return np.clip(np.rint(idx+local),0,255).astype(np.uint8)


def candidatos(idx, im):
    reducido = cal.reducir(idx)
    t = filtros(im)
    direccion_28 = cerrar(reducido,t,14)
    direccion_72 = cerrar(reducido,t,36)
    preserva_borde = guia(reducido,t[0])
    penaliza = islas(reducido)
    return {
        "ref_continuidad_56": trasladar(idx,direccion_28),
        "ref_continuidad_144": trasladar(idx,direccion_72),
        "ref_filtro_guiado": trasladar(idx,preserva_borde),
        "ref_islas_compactas": trasladar(idx,penaliza),
        "ref_continuidad_islas": trasladar(idx,.6*direccion_72 + penaliza),
        "ref_continuidad_guiada": trasladar(idx,.6*direccion_72 + preserva_borde),
    }


def ejecutar():
    for i, _, val, _ in ronda.cohortes():
        ruta = SALIDA/f"pliegue{i}_robustez.npz"
        if ruta.exists():
            continue
        carpeta = SALIDA/"mapas_referencia"/f"pliegue{i}"

        def obtener(n, im):
            return candidatos(cal.mapas_ref(carpeta,n)[cal.REFERENCIA],im)

        h = cal.plegar(val,obtener,cal.obtener_muestras(i),"robustez")
        previo.guardar_npz(ruta,nombres=np.array(val),**h)
    hist = cal.cargar_hist_patron("pliegue{i}_mezclas.npz")
    hist.update(cal.cargar_hist_patron("pliegue{i}_robustez.npz"))
    base.guardar(SALIDA/"robustez.json",cal.resumir(hist))


if __name__ == "__main__":
    ejecutar()
