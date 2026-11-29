# MAINTiDOC – livrable 2 : RAG multimodal (ingestion, recherche, contrôle d'accès)

Assistant documentaire **multimodal** pour les techniciens et responsables de maintenance d'équipements
respiratoires à domicile (ventilateurs Astral, Trilogy Evo, LUISA ; moniteurs Radical-7, SenTec, CapnoStat).
Version rendue : tag **`v0.2-L2`**.

**Équipe :** LASRI – OUALI – SIHADI · **Module :** IA générative multimodale – EMSI 2026

### Versions rendues

| Livrable | Tag | Lien |
|---|---|---|
| L1 – Cadrage, corpus et architecture | `v0.1-L1` | https://github.com/sihadi/maintidoc/tree/v0.1-L1 |
| L2 – RAG multimodal (ingestion, recherche, contrôle d'accès) | `v0.2-L2` | https://github.com/sihadi/maintidoc/tree/v0.2-L2 |

La branche `main` contient toujours la version la plus récente ; chaque livrable reste consultable par son tag.

> Aide documentaire uniquement : MaintiDoc ne pilote aucun équipement et ne remplace ni les procédures de
> sécurité ni un technicien habilité. Utilisateurs, historiques et documents `SYN_*` sont **fictifs**.

## Ce que fait le livrable 2

1. **Ingestion** (`scripts/ingest.py`) : PyMuPDF extrait texte, tableaux (Markdown), figures et schémas
   vectoriels ; Tesseract fait l'OCR des pages scannées ; chaque élément reçoit les métadonnées de
   `corpus/inventaire.csv` (document_id, version, page, element_id, type, equipement_id, famille, groupes).
   Les figures sont conservées en PNG avec un lien vers leur page (pour le VLM de la semaine 3).
2. **Indexation** : BGE-M3 pour les passages, tableaux et textes OCR ; CLIP multilingue pour les figures,
   photos et pages ; deux collections **Qdrant** avec les métadonnées en charge utile.
3. **Recherche** (`rechercher()`, `POST /search`, page Streamlit « Recherche (L2) ») : recherche textuelle,
   visuelle et par photo **sur le seul périmètre autorisé**, fusion **RRF**, top 5 avec document, page, type,
   extrait ou miniature, score.
4. **Contrôle d'accès** : filtre de groupes **dans** chaque requête Qdrant, ouverture de page / image refusée
   hors périmètre (403), tests automatiques `tests/test_acces.py`.
5. **Évaluation** : 20 questions (`eval/questions_test.csv`), texte seul vs texte + images, Recall@5 et MRR@10.

## Installation (clone neuf)

Prérequis : Python 3.12+ (testé 3.14), Git LFS (corpus), Tesseract 5 avec `fra` et `eng`
(Windows : `winget install UB-Mannheim.TesseractOCR` ; Linux : `apt install tesseract-ocr tesseract-ocr-fra`),
Docker (optionnel). Aucun GPU requis.

```bash
git clone https://github.com/sihadi/maintidoc.git && cd maintidoc && git checkout v0.2-L2
git lfs pull                                   # récupère les PDF et images du corpus (≈ 460 Mo)
python -m venv .venv
.venv\Scripts\activate                         # Linux/macOS : source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
pip install -e . --no-deps
copy .env.example .env                         # Linux/macOS : cp ; aucun secret requis en local
```

Les **13 vidéos** du corpus (356 Mo, YouTube) ne sont pas versionnées (droits, quota Git LFS) : elles sont
listées avec leur titre dans `corpus/inventaire.csv` ; l'ingestion les ignore si `corpus/videos/` est absent.
Les chiffres d'indexation ci-dessous incluent les vidéos.

Par défaut tout fonctionne **sans service** : Qdrant embarqué (`data/qdrant`), SQLite, images sur disque.
Avec Docker, Qdrant, PostgreSQL et MinIO sont lancés par `docker compose` (voir plus bas).

## Commandes

| Étape | Commande |
|---|---|
| Ingestion + indexation (tout le corpus, reprise automatique) | `python scripts/ingest.py --corpus corpus/` |
| Essai rapide sur 5 documents | `python scripts/ingest.py --corpus corpus/ --only synthetique --limit 5` |
| API (FastAPI) | `uvicorn maintidoc.api.main:app --port 8000` |
| Page de test (Streamlit) | `streamlit run src/maintidoc/ui/streamlit_app.py` (comptes `tech_vent`, `tech_monit`, `resp_maint`, mot de passe `demo`) |
| Tests (dont contrôle d'accès) | `pytest tests/` |
| Évaluation de la recherche + Recall@5 / MRR@10 | `python scripts/evaluer_recherche.py --configurations texte texte_images avancee` |
| Benchmarks d'outils | `eval/benchmarks/` (voir « Benchmarks ») |

Recherche en Python :

```python
from maintidoc.acces import get_user
from maintidoc.recherche.recherche import rechercher

r = rechercher("Que signifie l'erreur système 140 ?", get_user("tech_vent"),
               photo=open("eval/photos/q16.jpg", "rb").read(), configuration="texte_images")
for res in r.resultats:
    print(res.rang, res.reference, res.type_element, res.score)
```

Recherche par l'API :

```bash
TOKEN=$(curl -s -X POST localhost:8000/auth/login -H "Content-Type: application/json" \
        -d '{"username":"tech_vent","password":"demo"}' | python -c "import sys,json;print(json.load(sys.stdin)['access_token'])")
curl -s -X POST localhost:8000/search -H "Authorization: Bearer $TOKEN" \
     -F "question=Comment remplacer le filtre à air de l'Astral ?" -F "photo=@eval/photos/q20.jpg"
curl -s -o /dev/null -w "%{http_code}\n" -H "Authorization: Bearer $TOKEN" \
     localhost:8000/documents/syn_historique_interventions_astral/pages/1      # 403 : réservé aux responsables
```

## Modèles et versions

| Rôle | Modèle (révision Hugging Face) | Licence |
|---|---|---|
| Embeddings texte | `BAAI/bge-m3` (`5617a9f61b02`), dense 1024 d, passages tronqués à 512 tokens | MIT |
| Encodeur image | `sentence-transformers/clip-ViT-B-32` (`327ab6726d33`), 512 d | MIT |
| Encodeur texte aligné CLIP | `sentence-transformers/clip-ViT-B-32-multilingual-v1` (`58edf8cada9e`) | Apache-2.0 |
| OCR | Tesseract 5.5.0 (`fra+eng`) via `pytesseract` | Apache-2.0 |
| Reranker (config. avancée, hors L2) | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (`1427fd652930`) | Apache-2.0 |
| Transcription vidéo (hors L2) | `faster-whisper` small (int8, CPU) | MIT |

Machine de référence : Windows 11, CPU uniquement, 17 Go de RAM, **pas de GPU** ; d'où le choix de modèles
« base » (CLIP B/32) et du mode CPU.

**Temps d'indexation du corpus complet** (241 fichiers : 125 PDF, 101 images, 13 vidéos ; manifeste
`data/index_manifest.json`) : **48 020 s ≈ 13 h 20** sur CPU, dont la transcription audio des vidéos et l'OCR de
181 pages scannées. Résultat : 24 062 points textuels (14 162 passages, 2 967 tableaux, transcriptions, textes
de figures) et 4 248 points visuels (3 431 figures, 181 pages scannées, 101 photos, 227 trames vidéo).

## Contrôle d'accès

`config/utilisateurs.yaml` définit trois utilisateurs **fictifs** : `tech_vent` (techniciens_ventilation),
`tech_monit` (techniciens_monitoring), `resp_maint` (responsables + deux familles). Les groupes d'un document
viennent de la colonne `groupe_acces` de l'inventaire. Le filtre est appliqué dans la requête Qdrant
(`indexation/index.py: build_filter`), revérifié par `/documents/{id}`, `/documents/{id}/pages/{n}` et
`/elements/{id}/image`. `pytest tests/test_acces.py` : 11 tests (question ciblant un document interdit dans les
3 configurations, espion sur le filtre Qdrant, photo exacte d'un élément interdit, 403 sur page et image…).

## Benchmarks

Environnement séparé (outils de comparaison hors `requirements.txt`) :

```bash
python -m venv .venv-bench && .venv-bench\Scripts\activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r eval/benchmarks/requirements-bench.txt
python eval/benchmarks/bench_extraction_pdf.py      # PyMuPDF vs pymupdf4llm vs LlamaIndex vs LlamaParse*
python eval/benchmarks/bench_ocr.py                 # Tesseract vs EasyOCR vs RapidOCR
python eval/benchmarks/bench_clip.py                # (environnement principal) CLIP multilingue vs SigLIP
```

\* LlamaParse est un service cloud : il exige `LLAMA_CLOUD_API_KEY` dans `.env` (jamais commitée) et envoie les
pages testées à LlamaCloud. Synthèse : `eval/benchmark_outils.csv`.

## Arborescence

```text
maintidoc/
├── README.md · requirements.txt · pyproject.toml · .env.example · .gitignore · Dockerfile · docker-compose.yml
├── config/utilisateurs.yaml          utilisateurs fictifs et groupes
├── src/maintidoc/
│   ├── ingestion/    inventory.py (inventaire.csv), extractors.py (PyMuPDF, images, vidéos), ocr.py, text.py (découpage)
│   ├── indexation/   encoders.py (BGE-M3, CLIP), index.py (Qdrant + filtre d'accès), pipeline.py (Indexer)
│   ├── recherche/    recherche.py (rechercher, configurations L2), retriever.py (canaux, RRF, reranker)
│   ├── acces/        utilisateurs.py (comptes, jetons), controle.py (règles d'accès par groupe)
│   ├── api/main.py   FastAPI (/search, /documents/{id}/pages/{n}, /elements/{id}/image…)
│   ├── ui/streamlit_app.py           page « Recherche (L2) » + assistant
│   └── agent/ generation/ mcp_server/   au-delà du L2 (semaines 3-4, voir ci-dessous)
├── scripts/          ingest.py, evaluer_recherche.py
├── tests/            test_acces.py (+ 59 autres tests)
├── eval/             questions_test.csv, jugements_pool.csv, photos/, benchmark_outils.csv, benchmarks/, resultats/
├── docs/             diagrammes/, veille/ (veille_rag.md, sources_veille.csv)
└── corpus/           documents/, images/, videos/, inventaire.csv (Git LFS)
```

## Au-delà du livrable 2 (déjà présent dans le dépôt)

Ces briques anticipent les semaines suivantes ; elles ne sont pas nécessaires pour évaluer le L2 :
configuration de recherche **avancée** (canal lexical des codes d'alarme, canal restreint à l'équipement
détecté, reranker cross-encoder), **ingestion vidéo** (trames clés + transcription horodatée faster-whisper),
**agent LangGraph** avec génération par VLM Qwen2.5-VL (Ollama ou vLLM distant), vérification des citations,
**serveur MCP** (historique et tickets avec approbation humaine signée), détection d'injection de prompt dans
les documents, quotas, suivi MLflow, et scripts d'affinage du reranker (`finetuning/`).

## Déploiement Docker

```bash
cp .env.example .env    # renseigner MAINTIDOC_AUTH_SECRET, MAINTIDOC_APPROVAL_SECRET, POSTGRES_PASSWORD, MINIO_ROOT_PASSWORD
docker compose up -d --build
docker compose exec api python scripts/ingest.py --corpus corpus/
```

Services : `qdrant` (serveur, recherche nettement plus rapide que le mode embarqué), `postgres`, `minio`,
`api` :8000, `ui` :8501, `mcp`, `mlflow` :5000.

## Limites connues

* Qdrant **embarqué** calcule les similarités en Python : 4 à 11 s par recherche sur 28 000 points (CPU).
  Le serveur Qdrant (Docker) est la cible pour la démonstration.
* Un seul processus peut ouvrir l'index embarqué : arrêter l'API avant de lancer `evaluer_recherche.py`, ou
  utiliser Qdrant en serveur (`MAINTIDOC_QDRANT_URL=http://localhost:6333`).
* L'indexation complète est longue sur CPU (≈ 13 h) ; `--only` / `--limit` permettent un essai rapide.
