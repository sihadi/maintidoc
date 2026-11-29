# MAINTiDOC – Livrable 2 : RAG multimodal (ingestion, recherche et contrôle d'accès)

**Équipe :** LASRI – OUALI – SIHADI · **Module :** IA générative multimodale – EMSI 2026 · **Dépôt :** tag `v0.2-L2`

> Le livrable transforme le corpus et l'architecture du L1 en un système qui fonctionne : 241 fichiers
> (125 PDF, 101 photos, 13 vidéos) découpés en **28 310 éléments** indexés en texte et en image dans Qdrant,
> une recherche multimodale filtrée par groupe **avant** la recherche, et une évaluation sur 20 questions.
> Résultat principal : la fusion texte + images atteint **Recall@5 = 0,94 et MRR@10 = 0,84** (vérité terrain
> complétée par pooling ; 0,44 en mesure stricte), **0 fuite d'accès** et **70 tests automatiques au vert**.

## 1. Architecture et écarts par rapport au livrable 1

![Architecture du livrable 2](../diagrammes/architecture_L2.svg)
*Chaîne d'ingestion (haut) et de recherche filtrée par groupe (bas) ; source : `docs/diagrammes/architecture_L2.svg`.*{: .legende}

L'architecture cible du L1 (interface → API + authentification → contrôle des droits → RAG texte + image →
index) est respectée. Écarts, tous justifiés :

| Écart | Justification |
|---|---|
| Recherche « hybride » du L1 réalisée en dense texte + visuel + photo ; BM25 complet reporté à la semaine 5 | Le L2 demande la fusion texte/images ; un canal lexical des codes d'alarme existe déjà (configuration avancée). |
| Stratégie OCR (question ouverte au L1) : Tesseract 5 retenu | Benchmark sur les pages scannées (§4.2). |
| Mode local sans service : Qdrant embarqué, SQLite, images sur disque ; PostgreSQL + MinIO + Qdrant serveur via Docker Compose | Machine de développement sans Docker permanent ; même code, choix par variables d'environnement. |
| Code organisé en `src/maintidoc/{ingestion, indexation, recherche, acces}`, `config/utilisateurs.yaml` | Conformité à la structure imposée par les consignes du L2. |
| Inventaire mis à jour : 219 → **241** entrées | +9 documents synthétiques (contradictoires, piégés, historiques fictifs), +13 vidéos ; 5 langues corrigées, 35 remarques précisées ; `document_id` renumérotés (suffixe de rang). Aucun retrait. |

## 2. Résumé de la veille (document séparé : `L2_MaintiDoc_LASRI-OUALI-SIHADI_Veille.pdf`)

Cinq thèmes (découpage, recherche hybride, recherche multimodale, accès, évaluation), 12 sources vérifiées
dont 6 primaires, publiées depuis 2023. Décisions **appliquées** et visibles dans le code : découpage selon la
structure avec tableaux et figures séparés [S7, S9] ; en-tête de contexte (titre | équipement | page) ajouté au
passage avant l'embedding, version sans LLM du « contextual retrieval » [S6] ; BGE-M3 multilingue [S3] ;
fusion RRF [S2] ; pré-filtrage d'accès dans la requête vectorielle [S1] et contenu documentaire traité comme
non fiable [S10] ; Recall@k / MRR sur jeu annoté [S8]. **Reportées** : BM25 complet et reranking (semaine 5),
métriques Ragas de fidélité (après la génération). **Écartées** : ColPali [S5] (pas de GPU), LlamaParse [S12]
(cloud, crédits, confidentialité, cf. benchmark).

## 3. Choix d'ingestion

**Extraction (PyMuPDF, imposé).** Par page : blocs de texte triés dans l'ordre de lecture ; tableaux détectés
par `find_tables()` et conservés en Markdown (lignes de codes d'alarme intactes) ; images intégrées ≥ 160 px,
dédoublonnées par empreinte (logos et en-têtes répétés filtrés) ; page riche en dessins vectoriels sans image
rendue en PNG (schémas). Chaque figure reçoit un **texte de contexte** : titre de section au-dessus, paragraphe
voisin, légende et OCR de l'image, ce qui la rend retrouvable par une question textuelle.

**OCR.** Une page de moins de 80 caractères qui contient une image est traitée comme scannée : rendu à
150 dpi, OCR Tesseract `fra+eng`, l'image de page est gardée comme élément visuel et le texte OCR est découpé
comme un passage. 181 pages scannées traitées (les 15 PDF `pdf_scanne` de l'inventaire + pages scannées
isolées).

**Découpage.** Récursif : paragraphe → phrase → mot, **1 000 caractères (≈ 250 tokens) avec 150 de
chevauchement**. Justification : une procédure de maintenance courte (5 à 9 étapes) ou une ligne de tableau de
dépannage tient dans un passage ; le chevauchement évite de séparer une condition d'alarme de son action ;
BGE-M3 est utilisé avec 512 tokens maximum, ce qui laisse la place à l'en-tête de contexte.

**Métadonnées.** Reprises de `inventaire.csv` : `document_id`, `version`, `page` (ou horodatage pour les vidéos),
`element_id` stable (`<document>:p<page>:<type><n>`), `element_type` (text, table, figure, page_scan, image,
video_frame, transcript), `equipement_ids`, `famille`, `groupes`, `usage_test`, chemin source. Les originaux
des figures sont enregistrés en PNG (`data/assets/<document>/p<page>_fig<n>.png`), liés à leur page.

Exemple d'élément indexé (figure, charge utile Qdrant) :

```json
{"element_id": "astral_100_150_cleaning_maintenance_017:p5:fig3", "document_id": "astral_100_150_cleaning_maintenance_017",
 "element_type": "figure", "page": 5, "asset_key": "astral_100_150_cleaning_maintenance_017/p5_fig3.png",
 "text": "Figure p.5 – Clinical guide. To remove and replace the expiratory flow sensor and antibacterial filter: 7. Insert a new blue membrane…",
 "lang": "en", "version": "non_documente", "famille": "ventilation", "equipement_ids": ["ASTRAL-100-150-01"],
 "groupes": ["techniciens_ventilation", "responsables"], "usage_test": "normal",
 "source_path": "documents/famille_1/astral_100_150/EN/astral-100-150-cleaning-maintenance.pdf"}
```

**Script unique.** `python scripts/ingest.py --corpus corpus/` relance toute la chaîne ; reprise automatique
(un fichier n'est marqué complet qu'après écriture et contrôle du nombre de points), `--only` / `--limit` pour
« commencer petit ». Corpus complet : 14 162 passages, 2 967 tableaux, 3 431 figures, 181 pages scannées,
101 photos, 227 trames et 62 transcriptions vidéo, en **13 h 20 sur CPU** (transcription audio comprise).

**Benchmark d'extraction PDF (complément, non exigé).** PyMuPDF est imposé, mais nous avons vérifié ce
qu'apporteraient pymupdf4llm, LlamaIndex et LlamaParse. Huit pages annotées à la main (listes numérotées,
tableaux simples et à cellules fusionnées, étapes illustrées, page scannée) ; score = part des phrases, items de
liste, lignes de tableau et figures attendus correctement restitués.

| Outil | Texte | Listes | Tableaux | Figures | **Qualité** | Temps (8 p.) | Mémoire | Licence | Décision |
|---|---|---|---|---|---|---|---|---|---|
| PyMuPDF (pipeline MaintiDoc) | 0,94 | 0,50 | **0,85** | **1,00** | **0,82** | 90 s | 325 Mo | AGPL-3.0 | **Retenu** (imposé) |
| LlamaParse v2 `cost_effective` (cloud) | **1,00** | 0,75 | 0,80 | **1,00** | **0,89** | 149 s | 53 Mo* | propriétaire, payant | Écarté |
| LlamaParse v2 `agentic` (cloud) | **1,00** | 0,75 | 0,80 | **1,00** | **0,89** | 163 s | 54 Mo* | propriétaire, payant | Écarté |
| pymupdf4llm | 0,75 | 0,75 | 0,65 | 0,50 | 0,66 | 54 s | 614 Mo | AGPL-3.0 | Écarté (plante sur 1 page) |
| LlamaIndex PDFReader (pypdf) | 0,88 | **0,94** | 0,00 | 0,00 | 0,45 | 75 s | 159 Mo | MIT | Écarté (ni tableaux ni images) |

\* mémoire du client seulement : le traitement a lieu sur les serveurs de LlamaCloud.

Lecture : LlamaParse est meilleur sur la page scannée (OCR intégré : 4/4 phrases contre 2/4) et conserve les
numéros de liste ; PyMuPDF reste meilleur sur le tableau de légende du guide Astral (P5), égal sur le tableau à cellules fusionnées (P6) et 1,7 fois plus rapide. L'écart
(+0,07) ne justifie pas d'envoyer les documents à un tiers ni de payer chaque page. Piste retenue : recoller
les numéros d'étape séparés de leur texte (défaut observé sur le manuel Masimo).

## 4. Indexation, recherche multimodale et benchmarks

**Modèles.** `BAAI/bge-m3` (révision `5617a9f61b02`, dense 1024 d, MIT) pour le texte ; CLIP
`clip-ViT-B-32` (`327ab6726d33`) pour les images et `clip-ViT-B-32-multilingual-v1` (`58edf8cada9e`,
Apache-2.0) pour projeter une question **en français** dans l'espace image. Le nom physique d'une collection
contient le modèle : changer d'encodeur ne mélange jamais deux espaces vectoriels.

**Recherche par photo.** La photo est encodée par l'encodeur image CLIP et comparée aux figures, pages
scannées, photos et trames vidéo autorisées ; c'est une troisième liste classée.

**Fusion.** Reciprocal Rank Fusion, `score = Σ 1/(60 + rang)`, sur les listes texte (30 candidats), visuel (30) et
photo (30). Un même élément (figure présente dans les deux index) cumule les votes. Top 5 restitué avec
document, page ou horodatage, type, extrait de 300 caractères ou miniature (URL contrôlée), score et canaux.

### 4.1 Encodeur texte-image (benchmark exigé, au moins 2 modèles)

Mêmes 4 248 images, mêmes questions, même machine. T1 : 10 questions FR → photos d'un équipement (précision@5) ;
T2 : 8 questions FR → figure précise ; T3 : 5 photos dégradées → figure précise (top 5).

| Modèle | T1 précision@5 | T2 (FR → figure) | T3 (photo → figure) | Figures attendues (top 5) | Encodage corpus | Mémoire | Licence | Décision |
|---|---|---|---|---|---|---|---|---|
| CLIP B/32 + texte multilingue (index du L2) | 0,14 | 0/8 (0/8 en top 10) | 2/5 | 2/13 (2/13) | 789 s | 1,2 Go | MIT + Apache-2.0 | Utilisé au L2, remplacé en semaine 3 |
| **SigLIP base multilingue** | **0,82** | 0/8 (**2/8** en top 10) | 2/5 (**3/5**) | 2/13 (**5/13**) | 2 766 s | 1,3 Go | Apache-2.0 | **Retenu** |
| CLIP B/32 texte anglais (témoin) | 0,22 | 0/8 (0/8) | 2/5 | 2/13 (2/13) | 504 s | 1,2 Go | MIT | Témoin |

Lecture : SigLIP comprend beaucoup mieux une question en français sur une photo d'équipement (précision@5
de 0,82 contre 0,14) et classe mieux les figures attendues (5/13 dans le top 10 contre 2/13), pour une mémoire
équivalente ; son encodage est 3,5 fois plus lent (46 min pour le corpus sur CPU, une seule fois). Le témoin
anglais montre que l'encodeur texte multilingue « distillé » de CLIP n'apporte presque rien sur ce domaine
technique. Retrouver une figure **précise** à partir de la seule question reste difficile pour tous les modèles
(0 à 2/8) : c'est le texte de contexte joint aux figures dans l'index BGE-M3 qui les fait remonter en pratique
(§6). **Décision de l'équipe** : SigLIP est retenu ; l'index visuel du L2, construit avant le benchmark, reste en
CLIP et sera réindexé avec SigLIP au début de la semaine 3 (changement d'une variable de configuration et de la
classe d'encodeur ; nouvelle collection Qdrant nommée d'après le modèle).

### 4.2 OCR (benchmark exigé, au moins 2 outils)

Cinq pages scannées de l'inventaire (`pdf_scanne`), rendues à 200 dpi : web imprimé FR avec bandeau, guide
patient FR, page EN, manuel Masimo **pivoté à 90°** en deux colonnes, liste FR. Qualité = similarité floue
moyenne de 25 lignes transcrites à la main, et part des lignes retrouvées à ≥ 90 %.

| Outil | Similarité | Lignes ≥ 90 % | Temps (5 p.) | Chargement | Mémoire | Licence | Décision |
|---|---|---|---|---|---|---|---|
| **Tesseract 5.5** (fra+eng) | 87,8 | 0,76 | **12 s** | 0,6 s | **154 Mo** | Apache-2.0 | **Retenu** |
| EasyOCR 1.7 (fr+en) | 83,6 | **0,80** | 310 s | 169 s | 3,7 Go | Apache-2.0 | Écarté |
| RapidOCR 1.2 (PP-OCR, ONNX) | **89,1** | 0,64 | 62 s | 1,8 s | 854 Mo | Apache-2.0 | Écarté |

Sur les 4 pages droites, Tesseract est le meilleur (similarité moyenne 98,6 contre 97,8 pour EasyOCR et 90,0
pour RapidOCR), et il est **5 à 25 fois plus rapide** et 5 à 24 fois plus sobre en mémoire, ce qui compte pour
181 pages sur CPU. RapidOCR doit son score moyen à la seule page pivotée (85,6 contre 44,5 pour Tesseract et
26,9 pour EasyOCR) : il détecte l'orientation des lignes, mais ses modèles par défaut perdent les accents et les
espaces du français (« Commentarrete-t-onl'appareil »). Piste retenue : détection d'orientation (Tesseract
OSD) avant l'OCR.

### 4.3 Outils imposés et outils hors cahier des charges

Outils **imposés et utilisés** : PyMuPDF, BGE-M3, encodeur compatible CLIP, Qdrant, PostgreSQL et MinIO (Docker),
FastAPI, Streamlit, Docker Compose. Outils **non exigés** que nous avons ajoutés :

| Outil | Rôle | Raison |
|---|---|---|
| Tesseract 5 + pytesseract | OCR local | Outil non fixé : retenu après benchmark |
| sentence-transformers, transformers, PyTorch (CPU) | Chargement des encodeurs | Standard pour BGE-M3 et CLIP |
| SQLite, disque local | Repli sans Docker de PostgreSQL et MinIO | Développement sur machine sans service |
| OpenCV, PyAV, faster-whisper | Trames clés et transcription des vidéos | Les 13 vidéos du corpus sont aussi recherchables |
| cross-encoder mMiniLM (reranker) | Reclassement (configuration avancée) | Préparation de la semaine 5, non utilisé par la config. L2 |
| LangGraph, SDK MCP, Ollama / Qwen2.5-VL, MLflow | Agent, outils MCP, VLM, suivi des runs | Semaines 3 à 4 anticipées (voir annexe) |
| pytest, ruff, Git LFS | Tests, qualité, stockage du corpus | Reproductibilité |
| pymupdf4llm, LlamaIndex, LlamaParse, EasyOCR, RapidOCR, SigLIP, rapidfuzz | Benchmarks uniquement (`.venv-bench`) | Comparaison, aucun n'est utilisé en production |

## 5. Contrôle d'accès

**Principe.** Trois utilisateurs **fictifs** dans `config/utilisateurs.yaml` (mots de passe PBKDF2) :
`tech_vent` (techniciens_ventilation), `tech_monit` (techniciens_monitoring), `resp_maint` (responsables et les
deux familles). Les groupes d'un document viennent de l'inventaire et sont copiés dans chaque point Qdrant.
(1) **Avant la recherche** : chaque requête Qdrant (texte, visuel, photo) porte le filtre
`groupes ∈ groupes_utilisateur` ; un utilisateur sans groupe est refusé. (2) **À l'affichage** :
`/documents/{id}`, `/documents/{id}/pages/{n}` et `/elements/{id}/image` revérifient les groupes (403) ; les
groupes sont relus côté serveur, jamais depuis le jeton. (3) Défense en profondeur : la réponse est bloquée si
un résultat hors périmètre apparaissait malgré le filtre.

**Tests** (`pytest tests/` : **70 réussis**, dont 11 dans `tests/test_acces.py`, sur de vrais documents extraits) :

| Test | Ce qui est démontré |
|---|---|
| Question ciblant un document d'un autre groupe (× 3 configurations) | Avec le titre exact, `tech_monit` ne voit jamais la procédure ventilation ni l'historique réservé aux responsables, et inversement |
| Espion sur `query_points` | Les 3 requêtes (texte, visuel, photo) partent avec le filtre de groupes |
| Photo exacte d'un élément interdit | La photo ne contourne pas le filtre ; contrôle positif pour l'utilisateur autorisé |
| Ouverture de page, de document et d'image | 200 pour le bon groupe, 403 sinon, y compris pour l'historique réservé aux responsables |
| API `/search` | Résultats limités au périmètre ; 401 sans jeton ; utilisateur sans groupe refusé |

En évaluation, les 2 questions d'accès (Q14, Q15) ne renvoient **aucun** document interdit dans les 3
configurations (vérification indépendante contre l'inventaire).

## 6. Résultats de l'évaluation

**Jeu de test** (`eval/questions_test.csv`) : 20 questions rédigées par l'équipe, 13 sur la ventilation et 7 sur
le monitoring, dont **5 avec photo** (photos tirées du corpus puis dégradées : rotation, flou, JPEG), 1 cas
**contradictoire** (filtre Trilogy : v1 « tous les 6 mois » contre v2 « une fois par an »), 2 cas **ambigus**
(« Comment remplacer le filtre ? », alarme sans équipement) et 2 cas d'**accès refusé**. Les éléments attendus
(document_id + page) ont été fixés par recherche par mots-clés dans les PDF, sans utiliser notre moteur.

**Deux vérités terrain.** *Stricte* : les éléments attendus initiaux. *Pooling* : après lecture des top 5 des
trois configurations, nous avons ajouté les pages qui répondent réellement à la question (59 jugements
justifiés dans `eval/jugements_pool.csv`). Le corpus contient en effet la même procédure dans 3 à 6
documents (guides FR, EN, ES, copies), ce que la mesure stricte compte à tort comme des échecs.

| Configuration | Top 5 strict | Recall@5 strict | MRR@10 strict | Top 5 pool | **Recall@5 pool** | **MRR@10 pool** | Photo (R@5 pool) | Accès | Temps / requête |
|---|---|---|---|---|---|---|---|---|---|
| Texte seul | 8/18 | 0,444 | 0,409 | 15/18 | 0,833 | 0,759 | 2/5 | 2/2 | 2,4 s |
| **Texte + images (RRF)** | 8/18 | 0,444 | 0,444 | **17/18** | **0,944** | **0,835** | **4/5** | 2/2 | 2,2 s |
| Avancée (hors L2 : lexical + équipement + reranker) | 8/18 | 0,444 | 0,345 | 16/18 | 0,889 | 0,803 | 3/5 | 2/2 | 10,9 s |

Recall@5 et MRR@10 sont calculés par `scripts/evaluer_recherche.py` (bonus). La fusion des images **double la
réussite des questions avec photo** (2/5 → 4/5) sans dégrader les questions textuelles (10/10). Le reranker
textuel de la configuration avancée améliore le classement des passages, mais déclasse les éléments visuels :
il ne sera activé qu'après adaptation (semaine 5). Détail par question : `resultats_evaluation.csv`.

**Analyse de 3 échecs**

| Question | Résultat obtenu | Cause probable | Piste de correction |
|---|---|---|---|
| Q17 (photo de la membrane bleue, « Comment remettre en place cette pièce bleue ? »), texte + images | Top 5 : pages « Raccordement de l'adaptateur de circuit » (guides FR/EN), absentes de la vérité terrain | Deux pièces bleues visuellement proches (adaptateur de circuit, membrane expiratoire) ; l'embedding CLIP global ne distingue pas ce détail sur une photo floue et pivotée | Encodeur plus fin (§4.1), recadrage multi-échelle, reclasser les candidats visuels avec le texte de la question |
| Q04 (« Comment retirer et remplacer le filtre à air de l'Astral 150 ? »), mesure stricte | Rang 1 : guide patient scanné `astral_045` p.14 ; puis 2 copies du guide utilisateur (`vjkodzajbqwowcz3_049` p.71–72) ; la page attendue n'est pas dans le top 5 | Redondance du corpus : 5 versions du même guide se partagent les places du top 5 | Regrouper les versions d'un même document (famille documentaire dans l'inventaire), dédoublonner les résultats et privilégier la version la plus récente |
| Q19 (photo du changeur de membrane SenTec), configuration avancée | Rang 1 : trame vidéo du **Radical-7** ; puis pages de pose du clip d'oreille SenTec | La photo n'apporte aucun indice d'équipement ; le reranker textuel ne sait pas juger une image et laisse passer un visuel hors sujet | Identifier l'équipement d'après la photo (plus proches photos d'équipement) pour filtrer ; ne pas appliquer un reranker textuel aux éléments visuels |

## 7. Captures d'écran

Page de test Streamlit « Recherche (L2) », API réelle, index complet.

![Recherche textuelle](captures/recherche_texte.png){: .capture}
*Recherche textuelle (`tech_vent`, texte + images) : les figures de la procédure « filtre à air » (manuel p.62) arrivent en tête, trouvées par les deux canaux ; chaque résultat donne document, page, type, extrait ou miniature, score et canaux.*{: .legende}

![Recherche avec photo](captures/recherche_photo.png){: .capture}
*Recherche avec photo (q16.jpg, écran Astral dégradé) : le canal « photo » retrouve le même écran numéroté (copie du guide utilisateur p.10, rang 3) ; les rangs 1 et 4, venus du texte, décrivent l'écran du LUISA : limite discutée au §6.*{: .legende}

![Accès refusé](captures/acces_refuse.png){: .capture}
*Accès refusé : `tech_monit` cherche « erreur 140 de l'Astral » et ne reçoit que des documents du monitoring ; l'ouverture directe de la fiche Astral `02_fiche_symptomes_erreur_140_028` est refusée (403).*{: .legende}

## 8. Difficultés rencontrées et répartition du travail

**Difficultés.** (1) Indexation longue sur CPU (13 h 20) : indexation reprenable fichier par fichier, avec
contrôle du nombre de points et prévention de la mise en veille. (2) Qdrant embarqué n'accepte qu'un seul
processus et calcule les similarités en Python (2 à 11 s par recherche) : Qdrant serveur en Docker pour la
démonstration. (3) Redondance du corpus (mêmes manuels en plusieurs versions et langues) qui fausse une
évaluation stricte : nous avons adopté le pooling et le mesurons explicitement. (4) LlamaParse : l'API v1 n'est
plus ouverte aux nouveaux comptes, et il a fallu réécrire l'appel en API v2. (5) Pages pivotées et scannées
mal lues par tous les OCR testés.

**Répartition.**

| Membre | Contributions |
|---|---|
| **SIHADI Aya** (majorité, tâches complexes) | Pipeline d'ingestion (PyMuPDF, OCR, découpage, métadonnées) et script unique ; indexation BGE-M3 / CLIP dans Qdrant ; recherche multimodale et fusion RRF ; API `/search` et page Streamlit ; contrôle d'accès et tests automatiques ; benchmarks (extraction PDF, OCR, encodeurs) ; script d'évaluation, Recall@5 / MRR@10 et pooling ; rédaction du rapport et de la veille ; briques au-delà du L2 |
| **LASRI** | Vérification des sources S1–S6 de la veille ; relecture du jeu de 20 questions et des pages attendues ; suggestion des cas ambigus ; test de l'installation depuis un clone neuf |
| **OUALI** | Vérification des sources S7–S12 ; contrôle de l'inventaire mis à jour ; relecture du README ; suggestion de questions avec photo ; captures d'écran |
| **Toute l'équipe** | Décisions finales sur les outils (benchmarks), analyse des résultats du L2 et des échecs |

## Annexe A – Au-delà du livrable 2 (déjà dans le dépôt)

Ces éléments anticipent les semaines 3 à 5 et sont testés (59 tests hors contrôle d'accès) :

- **Configuration de recherche avancée** : canal lexical exact pour les codes d'alarme (« 140 », « E-07 »),
  canal restreint à l'équipement détecté dans la question, reranker cross-encoder multilingue, diversité
  (2 éléments au plus par page, une place réservée au meilleur visuel).
- **Vidéos** : 13 vidéos découpées en trames clés (changement de scène) et en transcriptions horodatées
  (faster-whisper) ; une réponse peut citer « vidéo @ 00:05:31 ».
- **Agent LangGraph** : contrôle d'accès → analyse de la photo par VLM (Qwen2.5-VL via Ollama ou vLLM distant) →
  recherche → historique MCP → génération sourcée → vérification des citations → brouillon de ticket avec
  `interrupt` d'approbation humaine.
- **Serveur MCP** (historique, tickets ouverts, création) : jeton d'approbation signé, lié à l'utilisateur et
  au hash du contenu exact, usage unique, clé d'idempotence.
- **Sécurité** : documents piégés du corpus (injection) neutralisés et délimités ; quotas par utilisateur ;
  budgets (appels modèle, MCP, durée) ; journalisation sans contenu brut.
- **Suivi et affinage** : MLflow, manifeste d'index versionné, scripts de construction d'un jeu
  (question, positif, négatif difficile) et d'affinage du reranker.

## Annexe B – Reproduire les résultats

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt && pip install -e . --no-deps
python scripts/ingest.py --corpus corpus/
pytest tests/
python scripts/evaluer_recherche.py --configurations texte texte_images avancee
python eval/benchmarks/bench_clip.py ; python eval/benchmarks/bench_ocr.py ; python eval/benchmarks/bench_extraction_pdf.py
```
