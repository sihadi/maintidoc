"""Benchmark des encodeurs texte-image compatibles CLIP (livrable 2 : au moins 2 modèles).

Options comparées dans les mêmes conditions (mêmes images, mêmes questions FR, même machine CPU) :
  * clip_b32_multilingue : CLIP ViT-B/32 (images) + clip-ViT-B-32-multilingual-v1 (texte, 50+ langues) – retenu ;
  * siglip_multilingue   : google/siglip-base-patch16-256-multilingual (texte et image natifs) ;
  * clip_b32_anglais     : CLIP ViT-B/32 d'origine (texte anglais seul) – témoin, mesure l'apport du multilingue.

Tâches (clip_reference.json) : T1 question FR -> photos d'équipement ; T2 question FR -> figure précise ;
T3 photo dégradée -> figure précise. Galerie : éléments visuels de l'index (data/maintidoc.db + data/assets).

    python eval/benchmarks/bench_clip.py [--modeles clip_b32_multilingue siglip_multilingue]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data"
REFERENCE = HERE / "clip_reference.json"

MODELES = {
    "clip_b32_multilingue": {"id": "sentence-transformers/clip-ViT-B-32 + clip-ViT-B-32-multilingual-v1",
                             "licence": "MIT (CLIP OpenAI) + Apache-2.0 (texte multilingue)"},
    "siglip_multilingue": {"id": "google/siglip-base-patch16-256-multilingual", "licence": "Apache-2.0"},
    "clip_b32_anglais": {"id": "sentence-transformers/clip-ViT-B-32 (texte anglais)", "licence": "MIT"},
}


def galerie() -> list[dict]:
    """Éléments visuels indexés dont l'image existe (documents présents dans l'inventaire)."""
    sys.path.insert(0, str(ROOT / "src"))
    from maintidoc.ingestion.inventory import load_inventory

    inventory = load_inventory()
    con = sqlite3.connect(f"file:{(DATA / 'maintidoc.db').as_posix()}?mode=ro", uri=True)
    rows = con.execute("select element_id, document_id, element_type, page, asset_key from elements "
                       "where asset_key is not null order by element_id").fetchall()
    out = []
    for element_id, document_id, element_type, page, asset_key in rows:
        meta = inventory.by_id.get(document_id)
        path = DATA / "assets" / asset_key
        if meta and path.exists():
            out.append({"element_id": element_id, "document_id": document_id, "type": element_type,
                        "page": page, "path": str(path), "equipement": meta.equipement_ids})
    return out


class Encoder:
    def __init__(self, nom: str) -> None:
        self.nom = nom
        if nom.startswith("clip_b32"):
            from sentence_transformers import SentenceTransformer

            self.image_model = SentenceTransformer("sentence-transformers/clip-ViT-B-32", device="cpu")
            self.text_model = (SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1",
                                                   device="cpu") if nom == "clip_b32_multilingue"
                               else self.image_model)
        else:
            from transformers import AutoModel, AutoProcessor

            name = "google/siglip-base-patch16-256-multilingual"
            self.model = AutoModel.from_pretrained(name).eval()
            self.processor = AutoProcessor.from_pretrained(name)

    def images(self, paths: list[str]):
        import numpy as np
        from PIL import Image

        out = []
        for start in range(0, len(paths), 32):
            batch = [Image.open(p).convert("RGB") for p in paths[start:start + 32]]
            if self.nom.startswith("clip_b32"):
                vec = self.image_model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
            else:
                import torch

                with torch.no_grad():
                    inputs = self.processor(images=batch, return_tensors="pt")
                    vec = self.model.get_image_features(**inputs).numpy()
                vec = vec / np.linalg.norm(vec, axis=1, keepdims=True)
            out.append(vec)
        return np.concatenate(out)

    def texts(self, texts: list[str]):
        import numpy as np

        if self.nom.startswith("clip_b32"):
            return self.text_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        import torch

        with torch.no_grad():
            inputs = self.processor(text=texts, padding="max_length", max_length=64, truncation=True,
                                    return_tensors="pt")
            vec = self.model.get_text_features(**inputs).numpy()
        return vec / np.linalg.norm(vec, axis=1, keepdims=True)


def worker(nom: str) -> None:
    import numpy as np
    import psutil

    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
    items = galerie()
    t0 = time.perf_counter()
    enc = Encoder(nom)
    chargement = time.perf_counter() - t0
    t0 = time.perf_counter()
    gallery = enc.images([it["path"] for it in items])
    duree_images = time.perf_counter() - t0

    photos = [i for i, it in enumerate(items) if it["type"] == "image"]
    resultats: dict[str, list] = {"t1": [], "t2": [], "t3": []}
    q1 = enc.texts([q["question"] for q in ref["t1_photos_equipement"]])
    for q, vec in zip(ref["t1_photos_equipement"], q1, strict=True):
        scores = gallery[photos] @ vec
        top = [items[photos[i]] for i in np.argsort(-scores)[:5]]
        resultats["t1"].append(sum(q["equipement"] in it["equipement"] for it in top) / 5)

    def rang(vec, attendus):
        order = np.argsort(-(gallery @ vec))[:10]
        expected = {(d, p) for d, p in attendus}
        return next((k + 1 for k, i in enumerate(order) if (items[i]["document_id"], items[i]["page"]) in expected),
                    None)

    q2 = enc.texts([q["question"] for q in ref["t2_figures"]])
    resultats["t2"] = [rang(vec, q["attendus"]) for q, vec in zip(ref["t2_figures"], q2, strict=True)]
    q3 = enc.images([str(ROOT / "eval" / q["photo"]) for q in ref["t3_photos"]])
    resultats["t3"] = [rang(vec, q["attendus"]) for q, vec in zip(ref["t3_photos"], q3, strict=True)]
    info = psutil.Process().memory_info()
    print(json.dumps({"resultats": resultats, "n_galerie": len(items), "chargement_s": round(chargement, 1),
                      "encodage_galerie_s": round(duree_images, 1),
                      "memoire_mo": round((getattr(info, "peak_wset", None) or info.rss) / 2**20)}))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--modeles", nargs="*", default=list(MODELES))
    parser.add_argument("--worker", choices=list(MODELES))
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if sys.platform == "win32":  # pas de mise en veille pendant la mesure (sinon temps faussés)
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    synthese = []
    for nom in args.modeles:
        print(f"→ {nom} …", flush=True)
        proc = subprocess.run([sys.executable, "-W", "ignore", __file__, "--worker", nom], capture_output=True,
                              text=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        if proc.returncode != 0:
            print(proc.stderr[-3000:])
            continue
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        r = data["resultats"]
        top5 = lambda ranks: sum(x is not None and x <= 5 for x in ranks)  # noqa: E731
        synthese.append({
            "modele": nom, "identifiant": MODELES[nom]["id"],
            "t1_precision@5_equipement": round(sum(r["t1"]) / len(r["t1"]), 2),
            "t2_figures_top5": f"{top5(r['t2'])}/{len(r['t2'])}",
            "t3_photos_top5": f"{top5(r['t3'])}/{len(r['t3'])}",
            "figures_attendues_top5": f"{top5(r['t2']) + top5(r['t3'])}/{len(r['t2']) + len(r['t3'])}",
            "rangs_t2": r["t2"], "rangs_t3": r["t3"], "n_galerie": data["n_galerie"],
            "encodage_galerie_s": data["encodage_galerie_s"], "chargement_s": data["chargement_s"],
            "memoire_max_mo": data["memoire_mo"], "licence": MODELES[nom]["licence"]})
        print(json.dumps(synthese[-1], ensure_ascii=False))
    if not synthese:
        return
    path, done = HERE / "synthese_clip.csv", {s["modele"] for s in synthese}
    previous = []
    if path.exists():  # conserve les modèles non relancés
        with path.open(encoding="utf-8") as handle:
            previous = [r for r in csv.DictReader(handle) if r["modele"] not in done]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(synthese[0]))
        writer.writeheader()
        writer.writerows(previous + synthese)


if __name__ == "__main__":
    main()
