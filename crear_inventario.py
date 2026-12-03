"""Genera un CSV por imagen y marca las anotaciones pendientes de revisión."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent
BEST_NAME = re.compile(
    r"[0-9a-f]{8}-(?P<grupo>[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})"
    r"_[A-Z]\d+_\d+_\d+_Best\.png",
    re.IGNORECASE,
)
CELL_NAME = re.compile(r"[0-9a-f]{8}-cell\d+\.png", re.IGNORECASE)


def inventariar(datos):
    coco = json.loads((datos / "coco" / "annotations.json").read_text(encoding="utf-8"))
    por_nombre = {item["file_name"]: item for item in coco["images"]}
    instancias = Counter(item["image_id"] for item in coco["annotations"])
    imagenes = sorted((datos / "images").glob("*.png"))
    if not imagenes or {p.name for p in imagenes} != por_nombre.keys():
        raise ValueError("La lista de imágenes en disco debe coincidir con COCO.")

    filas = []
    por_hash = defaultdict(list)
    for imagen in imagenes:
        ficha = por_nombre[imagen.name]
        mascara = datos / "masks_png" / imagen.name
        etiqueta = datos / "labels" / imagen.with_suffix(".txt").name
        if not etiqueta.is_file():
            raise FileNotFoundError(etiqueta)
        with Image.open(imagen) as original, Image.open(mascara) as mask:
            ancho, alto = original.size
            if original.size != mask.size or original.size != (ficha["width"], ficha["height"]):
                raise ValueError(f"Dimensiones inconsistentes en {imagen.name}")
            if mask.mode != "L" or mask.getextrema()[1] > 1:
                raise ValueError(f"Se esperaba una máscara en escala de grises con valores 0 y 1: {mascara}")
            pixeles_miotubo = mask.histogram()[1]
            hash_mascara = hashlib.sha256(mask.tobytes()).hexdigest()

        numero_instancias = instancias[ficha["id"]]
        porcentaje = 100 * pixeles_miotubo / (ancho * alto)
        grupo = BEST_NAME.fullmatch(imagen.name)
        hash_imagen = hashlib.sha256(imagen.read_bytes()).hexdigest()
        motivos = []
        if not pixeles_miotubo:
            motivos.append("mascara_vacia")
        if porcentaje >= 50:
            motivos.append("cobertura_mayor_o_igual_a_50_pct")
        if bool(pixeles_miotubo) != bool(numero_instancias):
            motivos.append("presencia_inconsistente_con_coco")

        fila = {
            "archivo": imagen.name,
            "familia": "Best" if grupo else "cell" if CELL_NAME.fullmatch(imagen.name) else "otra",
            "grupo_nombre": grupo["grupo"].lower() if grupo else "",
            "ancho": ancho,
            "alto": alto,
            "pixeles_miotubo": pixeles_miotubo,
            "porcentaje_miotubo": f"{porcentaje:.8f}",
            "instancias_coco": numero_instancias,
            "mascara_vacia": int(not pixeles_miotubo),
            "sha256_imagen": hash_imagen,
            "sha256_pixeles_mascara": hash_mascara,
            "copias_exactas": 1,
            "conflicto_mascara": 0,
            "estado_revision": "",
            "motivos_revision": motivos,
        }
        filas.append(fila)
        por_hash[hash_imagen].append(fila)

    for copias in por_hash.values():
        conflicto = len({fila["sha256_pixeles_mascara"] for fila in copias}) > 1
        for fila in copias:
            motivos = fila["motivos_revision"]
            if conflicto:
                motivos.append("copias_exactas_con_mascaras_distintas")
            fila["copias_exactas"] = len(copias)
            fila["conflicto_mascara"] = int(conflicto)
            fila["estado_revision"] = "pendiente" if motivos else "sin_alerta_automatica"
            fila["motivos_revision"] = "|".join(motivos)
    return filas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=ROOT / "vt" / "vt")
    parser.add_argument("--salida", type=Path, default=ROOT / "inventario_vt.csv")
    args = parser.parse_args()
    filas = inventariar(args.datos)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open("w", encoding="utf-8-sig", newline="") as archivo:
        writer = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        writer.writeheader()
        writer.writerows(filas)
    print(f"{len(filas)} imágenes inventariadas en {args.salida}")


if __name__ == "__main__":
    main()
