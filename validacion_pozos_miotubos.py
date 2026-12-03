"""Evaluar dos pirámides equilibradas dejando fuera un pozo completo por vez."""

import argparse
from datetime import datetime, timezone

import calibracion_miotubos as cal
import numpy as np

ronda, previo, base = cal.ronda, cal.previo, cal.base
SALIDA = ronda.SALIDA
MODELOS = ("convnext_equilibrado", "swin_equilibrado")
CANDIDATOS = (*MODELOS, "mezcla_mitad")


def ahora():
    return datetime.now(timezone.utc)


def evaluar(nombres, modelos):
    hists = {}
    for _, (im, real) in previo.cargar_imagenes(nombres):
        preds = {k: ronda.prediccion(modelo, im, ronda.VARIANTES[k][1], True) for k, modelo in modelos.items()}
        preds["mezcla_mitad"] = cal.mezclar(preds[MODELOS[0]], preds[MODELOS[1]], .50)
        for k, mapa in preds.items():
            hists.setdefault(k, []).append(base.conteos_pixeles(mapa, real))
    return {k: np.stack(v) for k, v in hists.items()}


def resumen(registros, total):
    if not registros:
        return dict(pozos=[], total_pozos=total, completo=False)
    agregadas = {}
    for variante in (*CANDIDATOS, "seleccion_interna"):
        for clave in ("externo_50", "externo_55"):
            filas = [r[clave][r["elegido"] if variante == "seleccion_interna" else variante] for r in registros]
            agregadas.setdefault(variante, {})[clave] = cal.agregar(filas)
    return dict(pozos=registros, total_pozos=total, completo=len(registros)==total, agregado=agregadas)


def ejecutar(limite):
    desarrollo, _ = base.inicializar()
    metadatos = {r["archivo"]: r for r in base.leer(ronda.MANIFIESTO)["desarrollo_elegible_placa_1"]}
    ronda.verificar_campos(desarrollo,metadatos)
    pozos = sorted(set(desarrollo.values()))
    carpeta = SALIDA / "pozos_individuales"
    carpeta.mkdir(exist_ok=True)
    registros = []
    for i, pozo in enumerate(pozos, 1):
        resultado = carpeta / f"{pozo}.json"
        if resultado.exists():
            registros.append(base.leer(resultado))
            continue
        if limite is not None and (limite-ahora()).total_seconds() < 9*60:
            break
        externo = sorted(n for n in desarrollo if desarrollo[n] == pozo)
        train = sorted(set(desarrollo)-set(externo))
        ajuste, calibracion = previo.separar_calibracion(train, metadatos)
        assert sum(map(len,(ajuste,calibracion,externo))) == len(set(ajuste+calibracion+externo))
        rutas = {k: carpeta / f"{pozo}_{k}.pt" for k in MODELOS}
        for k, dest in rutas.items():
            ronda.entrenar(k, ajuste, dest, 8100+i)
        modelos = {k: ronda.restaurar(k,dest) for k,dest in rutas.items()}
        print("pozo individual", pozo, "calibración", len(calibracion), flush=True)
        h_cal = evaluar(calibracion,modelos)
        opciones = {t:{k: previo.punto(hist.sum(axis=0), objetivo=t) for k,hist in h_cal.items()}
                    for t in (.50,.55)}
        elegido = max(opciones[.50],key=lambda k:(opciones[.50][k]["precision"],opciones[.50][k]["ap"]))
        decision = dict(elegido=elegido, ajuste=ajuste, calibracion=calibracion,
                        externo=externo, meta_50=opciones[.50], meta_55=opciones[.55])
        base.guardar(carpeta/f"{pozo}_decision.json",decision)
        h_ext = evaluar(externo,modelos)
        previo.guardar_npz(carpeta/f"{pozo}_externo.npz", nombres=np.array(externo), **h_ext)
        reg = dict(pozo=pozo,elegido=elegido, n=[len(s) for s in (ajuste,calibracion,externo)])
        for t in (.50,.55):
            reg[f"externo_{int(100*t)}"] = {k:base.metricas(hist.sum(axis=0),opciones[t][k]["umbral"])
                                           for k,hist in h_ext.items()}
        base.guardar(resultado,reg)
        registros.append(reg)
        base.guardar(SALIDA/"validacion_pozos.json",resumen(registros,len(pozos)))
        del modelos
        ronda.torch.cuda.empty_cache()
        print("pozo individual",pozo,elegido,reg["externo_50"][elegido],flush=True)
    base.guardar(SALIDA/"validacion_pozos.json",resumen(registros,len(pozos)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hasta", help="Hora límite UTC en formato ISO 8601.")
    args = parser.parse_args()
    ejecutar(datetime.fromisoformat(args.hasta) if args.hasta else None)
