# Veille sur les bonnes pratiques RAG multimodal – MaintiDoc (livrable 2)

Équipe LASRI – OUALI – SIHADI · Module IA générative multimodale – EMSI 2026

## 1. Méthode

**Questions posées.** Comment découper des manuels de maintenance riches en procédures numérotées, tableaux de
codes d'alarme et figures ? Faut-il combiner mots-clés et embeddings, et comment fusionner les listes ?
Comment retrouver une figure à partir d'une question en français ou d'une photo ? Où appliquer le contrôle
d'accès pour qu'un document interdit ne sorte jamais ? Comment mesurer la recherche avant la génération ?

**Outils.** Documentation officielle (Qdrant, PyMuPDF, Ragas, LlamaParse, Hugging Face), arXiv pour les
articles, OWASP pour la sécurité ; un assistant IA a servi à proposer des pistes et à vérifier les liens, mais
chaque source retenue a été ouverte et lue (colonne `verifie_par` de `sources_veille.csv`).
**Période.** 24 au 28 novembre 2026. 12 sources retenues (dont 6 primaires : 5 articles, 1 rapport technique,
et 5 documentations officielles), toutes publiées ou mises à jour depuis 2023. L'article fondateur de la RRF
(Cormack et al., 2009) n'a pas pu être ouvert (redirections) : il n'est pas compté.

## 2. Fiches thématiques

### 2.1 Découpage des documents

- **Problème.** Un passage trop long dilue la similarité ; trop court, il coupe une procédure ou sépare un code
  d'alarme de son action. Les tableaux aplatis en texte perdent l'association ligne/colonne.
- **Approches.** Blocs de taille fixe avec chevauchement ; découpage récursif (paragraphe → phrase → mot) ;
  découpage par éléments de structure (titres, tableaux, figures) [S7] ; ajout d'un contexte au passage avant
  l'encodage (« contextual retrieval ») [S6].
- **Avantages / limites.** Le découpage par éléments améliore nettement la recherche sur des rapports structurés
  [S7] mais dépend de la qualité de l'analyse de mise en page. Le contexte ajouté réduit de 35 % les échecs de
  recherche dans l'étude d'Anthropic [S6], au prix d'un texte plus long à encoder.
- **Retenu pour MaintiDoc.** Découpage récursif à 1 000 caractères, chevauchement 150 (≈ 250 tokens, une
  procédure courte ou un sous-chapitre), tableaux extraits à part en Markdown par `find_tables()` [S9], figures
  et pages scannées comme éléments visuels séparés ; en-tête « titre | équipement | page » ajouté à chaque
  passage avant l'embedding (version légère de [S6], sans appel LLM).

### 2.2 Recherche hybride et fusion

- **Problème.** Les embeddings captent le sens (« fuite », « leak ») mais confondent les codes proches
  (« 140 » vs « 104 ») ; les mots-clés font l'inverse.
- **Approches.** BM25 + dense ; vecteurs creux (BGE-M3 sait produire dense, creux et multi-vecteurs [S3]) ;
  fusion par score normalisé ou par rang (Reciprocal Rank Fusion, supportée nativement par Qdrant [S2]).
- **Avantages / limites.** La RRF n'exige aucune calibration des scores et combine des listes hétérogènes
  (texte, image, photo). Anthropic mesure –49 % d'échecs en ajoutant BM25 aux embeddings contextuels [S6].
  Limite : la RRF ignore l'écart de score réel entre deux rangs.
- **Retenu.** RRF (k = 60) entre recherche textuelle, visuelle et photo (configuration du livrable). Un canal
  lexical limité aux codes d'alarme est implémenté dans la configuration « avancée ». Un BM25 complet est
  reporté à la semaine 5 (à comparer sur le même jeu de questions).

### 2.3 Recherche multimodale

- **Problème.** Une partie de la réponse est dans les figures (étapes illustrées, écrans, voyants) ; le
  technicien interroge en français, les manuels sont souvent en anglais.
- **Approches.** (a) Encodeur texte-image de type CLIP / SigLIP [S4], avec un encodeur texte multilingue aligné
  [S11] ; (b) description des images par un modèle vision-langage, puis indexation du texte ; (c) recherche
  directe sur l'image de la page entière, sans OCR, par un VLM multi-vecteurs (ColPali [S5]).
- **Avantages / limites.** (a) est léger et fonctionne sur CPU, mais comprend mal le texte fin d'un schéma ;
  (b) est précis mais coûteux (un appel VLM par figure) ; (c) donne l'état de l'art sur les documents visuels
  [S5] mais exige un GPU et un index multi-vecteurs volumineux.
- **Retenu.** (a) : CLIP ViT-B/32 multilingue au livrable 2 ; le benchmark désigne SigLIP multilingue
  (précision@5 de 0,82 contre 0,14 sur des questions FR), adopté en semaine 3 ; texte de contexte (titre, légende, OCR de l'image) joint à chaque figure dans l'index textuel.
  (c) écarté pour l'instant (machine sans GPU) ; (b) reporté à la semaine 3 (VLM disponible).

### 2.4 Métadonnées et contrôle d'accès

- **Problème.** Un RAG peut divulguer un document interdit via les passages retrouvés ; c'est le risque
  LLM02 « Sensitive Information Disclosure » et LLM08 « Vector and Embedding Weaknesses » de l'OWASP [S10].
- **Approches.** Post-filtrage des résultats (simple mais fuite possible et top-k amputé) ; pré-filtrage par
  métadonnées dans la requête vectorielle [S1] ; collections séparées par groupe.
- **Avantages / limites.** Le filtrage de charge utile Qdrant [S1] garantit que les points hors périmètre ne
  sont jamais lus et conserve un top-k complet ; il suppose des métadonnées exactes à l'ingestion.
- **Retenu.** Groupes repris de `inventaire.csv` dans chaque point ; filtre `groupes ∈ groupes_utilisateur`
  dans chaque requête Qdrant (texte, image, photo) ; revérification à l'ouverture d'une page, d'un document ou
  d'une image (403) ; contenu des documents traité comme non fiable (injection, LLM01 [S10]).

### 2.5 Évaluation

- **Problème.** Sans mesure, impossible de savoir si un réglage aide ; la génération (semaine 3) dépend d'abord
  de la recherche.
- **Approches.** Métriques de recherche (Recall@k, MRR, nDCG) sur un jeu annoté ; métriques RAG de bout en bout
  (context precision / recall, faithfulness, response relevancy) proposées par Ragas [S8].
- **Avantages / limites.** Les métriques de recherche sont simples et reproductibles mais dépendent de la
  complétude des réponses attendues (une même procédure existe en plusieurs langues et versions). Ragas couvre
  la réponse mais s'appuie sur un LLM juge.
- **Retenu.** 20 questions annotées (5 photos, cas ambigus, contradictoires et d'accès), Recall@5 et MRR@10 par
  script, mesure « stricte » et mesure après jugement des résultats mis en commun (pooling). Ragas reporté à la
  semaine 5, une fois la génération en place.

## 3. Tableau de synthèse

| Bonne pratique | Sources | Décision | Justification pour MaintiDoc |
|---|---|---|---|
| Découper selon la structure (paragraphes, tableaux, figures) plutôt qu'en blocs fixes | [S7], [S9] | Appliquée | Manuels organisés en procédures numérotées et tableaux de codes (`ingestion/text.py`, `extractors.py`) |
| Ajouter un contexte (titre, équipement, page) au passage avant l'embedding | [S6] | Appliquée | Distingue des passages quasi identiques d'équipements différents (`indexation/pipeline.py`) |
| Embeddings multilingues pour question FR / manuel EN | [S3] | Appliquée | Corpus FR/EN/ES/DE ; BGE-M3 (`indexation/encoders.py`) |
| Fusion des listes par Reciprocal Rank Fusion | [S2] | Appliquée | Fusion sans calibration des listes texte, image et photo (`recherche/recherche.py`) |
| Recherche hybride complète mots-clés (BM25) + embeddings | [S6], [S2] | Reportée (semaine 5) | Canal lexical des codes d'alarme déjà présent en configuration avancée ; BM25 à mesurer |
| Pré-filtrage d'accès par métadonnées dans la requête vectorielle | [S1], [S10] | Appliquée | Un document interdit n'est jamais lu (`indexation/index.py`, `tests/test_acces.py`) |
| Encodeur texte-image multilingue pour retrouver les figures | [S11], [S4] | Appliquée | CLIP multilingue au L2 ; le benchmark désigne SigLIP (précision@5 0,82 contre 0,14), réindexation en semaine 3 |
| Recherche directe sur l'image de la page (ColPali) | [S5] | Écartée | Pas de GPU ; index multi-vecteurs trop lourd pour le prototype CPU |
| Reranking cross-encoder des candidats | [S6] | Reportée (semaine 5) | Non demandé au L2 ; implémenté (config. avancée) mais à évaluer finement |
| Évaluer la recherche avec Recall@k / MRR sur un jeu annoté | [S8] | Appliquée | `scripts/evaluer_recherche.py` |
| Évaluer réponse et fidélité (faithfulness) avec Ragas | [S8] | Reportée (semaine 5) | Nécessite la génération (semaine 3) |
| Analyse de mise en page par service cloud (LlamaParse) | [S12] | Écartée | Benchmark : qualité 0,887 contre 0,822 pour PyMuPDF, mais envoi des documents à un tiers, crédits payants par page, pas de mode hors ligne ; PyMuPDF imposé |
| Traiter le texte des documents comme non fiable | [S10] | Appliquée | Documents piégés du corpus neutralisés (`security.py`) |

## 4. Sources

Voir `sources_veille.csv` (une ligne par source, date de consultation, membre vérificateur).

- [S1] Qdrant – *Filtering*. https://qdrant.tech/documentation/concepts/filtering/
- [S2] Qdrant – *Hybrid and Multi-Stage Queries*. https://qdrant.tech/documentation/concepts/hybrid-queries/
- [S3] Chen et al., *M3-Embedding…* (BGE-M3), arXiv:2402.03216, 2024.
- [S4] Zhai et al., *Sigmoid Loss for Language Image Pre-Training* (SigLIP), arXiv:2303.15343, 2023.
- [S5] Faysse et al., *ColPali: Efficient Document Retrieval with Vision Language Models*, arXiv:2407.01449, 2024 (ICLR 2025).
- [S6] Anthropic, *Introducing Contextual Retrieval*, sept. 2024. https://www.anthropic.com/news/contextual-retrieval
- [S7] Jimeno Yepes et al., *Financial Report Chunking for Effective Retrieval Augmented Generation*, arXiv:2402.05131, 2024.
- [S8] Ragas – *List of available metrics*, déc. 2025. https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/
- [S9] PyMuPDF – *Page* (`find_tables`). https://pymupdf.readthedocs.io/en/latest/page.html
- [S10] OWASP GenAI Security Project – *2025 Top 10 Risk & Mitigations for LLMs and Gen AI Apps*. https://genai.owasp.org/llm-top-10/
- [S11] sentence-transformers – *clip-ViT-B-32-multilingual-v1* (fiche modèle). https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1
- [S12] LlamaIndex – *LlamaParse, Getting Started*. https://developers.llamaindex.ai/python/cloud/llamaparse/getting_started
