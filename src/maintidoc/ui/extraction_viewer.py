"""Explorateur d'extraction : visualiser le texte et les images extraits d'un fichier du corpus.

Lancement : streamlit run src/maintidoc/ui/extraction_viewer.py --server.port 8502
N'utilise pas l'index (fonctionne pendant une indexation) ; les images extraites sont
écrites dans extraction_test/assets.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.environ["MAINTIDOC_DATA_DIR"] = str(ROOT / "extraction_test")  # avant tout import de la configuration

import streamlit as st  # noqa: E402

from maintidoc.config import get_settings  # noqa: E402
from maintidoc.ingestion.extractors import extract  # noqa: E402
from maintidoc.ingestion.inventory import load_inventory  # noqa: E402
from maintidoc.ingestion.ocr import ocr_available  # noqa: E402
from maintidoc.storage import get_asset_store  # noqa: E402

TYPE_LABELS = {"text": "Texte", "table": "Tableau", "figure": "Figure", "page_scan": "Page scannée (OCR)",
               "image": "Photo", "video_frame": "Trame vidéo", "transcript": "Transcription audio"}

st.set_page_config(page_title="Explorateur d'extraction", page_icon=":material/document_scanner:", layout="wide")


@st.cache_resource
def inventory():
    return load_inventory()


@st.cache_data(show_spinner=False, max_entries=20)
def run_extraction(relative_path: str, transcribe: bool) -> list[dict]:
    settings = get_settings()
    settings.transcribe_videos = transcribe
    path = settings.corpus_dir / relative_path
    return [element.model_dump() for element in extract(path, inventory().meta_for(path))]


@st.cache_data(show_spinner=False, max_entries=500)
def load_asset(key: str) -> bytes:
    return get_asset_store().get(key)


inv = inventory()
files = [inv.relative(p) for p in inv.iter_files()]

with st.sidebar:
    st.header("Fichier à extraire", divider="gray")
    kind = st.segmented_control("Type", ["documents", "images", "videos"], default="documents", key="kind")
    folders = sorted({f.rsplit("/", 1)[0] for f in files if f.startswith(kind or "documents")})
    folder = st.selectbox("Dossier", folders, key="folder")
    names = sorted(f.rsplit("/", 1)[1] for f in files if f.rsplit("/", 1)[0] == folder)
    name = st.selectbox("Fichier", names, key="file")
    transcribe = kind == "videos" and st.toggle("Transcrire l'audio (lent)", value=False, key="transcribe")
    launch = st.button("Lancer l'extraction", type="primary", icon=":material/play_arrow:", width="stretch")
    st.caption(f"OCR Tesseract : {'actif' if ocr_available() else 'indisponible'}")

st.title("Explorateur d'extraction")
selected = f"{folder}/{name}".replace("\\", "/") if folder and name else None
if launch and selected:
    st.session_state["extracted"] = (selected, transcribe)
if "extracted" not in st.session_state:
    st.info("Choisissez un fichier dans le panneau latéral puis lancez l'extraction.", icon=":material/arrow_back:")
    st.stop()

relative, transcribe_flag = st.session_state["extracted"]
meta = inv.meta_for(get_settings().corpus_dir / relative)
with st.spinner(f"Extraction de {Path(relative).name}…"):
    elements = run_extraction(relative, transcribe_flag)

st.subheader(meta.titre or meta.document_id)
st.caption(f"`{relative}` · document_id `{meta.document_id}` · version {meta.version or '—'} · "
           f"langue {meta.langue or '?'} · groupes {', '.join(meta.groupes)}")
counts = Counter(e["element_type"] for e in elements)
row = st.container(horizontal=True)
with row:
    st.metric("Éléments", len(elements), border=True)
    for element_type, count in counts.most_common():
        st.metric(TYPE_LABELS.get(element_type, element_type), count, border=True)
    st.metric("Équipements", ", ".join(meta.equipement_ids) or "—", border=True)

filters = st.container(horizontal=True, vertical_alignment="bottom")
with filters:
    types = st.pills("Types affichés", list(counts), default=list(counts), selection_mode="multi",
                     format_func=lambda t: TYPE_LABELS.get(t, t), key="types")
    pages = sorted({e["page"] for e in elements if e["page"]})
    page = st.selectbox("Page", ["toutes", *pages], key="page") if pages else "toutes"
    search = st.text_input("Rechercher dans le texte", key="search")

shown = [e for e in elements if e["element_type"] in (types or [])
         and (page == "toutes" or e["page"] == page)
         and (not search or search.lower() in e["text"].lower())]
st.caption(f"{len(shown)} élément(s) affiché(s)")

for element in shown[:200]:
    where = f"page {element['page']}" if element["page"] else f"t = {element['start_s']} s"
    label = TYPE_LABELS.get(element["element_type"], element["element_type"])
    with st.container(border=True):
        st.markdown(f"**{label}** · {where} · langue `{element['lang'] or '?'}` · {len(element['text'])} caractères  \n"
                    f"`{element['element_id']}`")
        if element["asset_key"]:
            left, right = st.columns([2, 3])
            with left:
                st.image(load_asset(element["asset_key"]), alt=f"Image de {element['element_id']}")
            with right:
                st.text(element["text"] or "(aucun texte associé)")
        elif element["element_type"] == "table":
            st.markdown(element["text"])
        else:
            st.text(element["text"])
if len(shown) > 200:
    st.caption("Affichage limité aux 200 premiers éléments : utilisez les filtres.")
