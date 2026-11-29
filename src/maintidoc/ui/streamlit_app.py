"""Interface technicien MAINTiDOC (Streamlit) – cliente de l'API FastAPI.

Lancement : streamlit run src/maintidoc/ui/streamlit_app.py
"""

from __future__ import annotations

import os

import requests
import streamlit as st

API = os.getenv("MAINTIDOC_API_URL", "http://localhost:8000").rstrip("/")
STATUS_LABELS = {
    "answered": ("Réponse sourcée", "green"),
    "needs_clarification": ("Clarification nécessaire", "orange"),
    "abstained": ("Abstention : sources insuffisantes", "orange"),
    "refused": ("Demande refusée", "red"),
    "awaiting_approval": ("Ticket en attente de votre approbation", "blue"),
    "ticket_created": ("Ticket créé", "green"),
    "ticket_rejected": ("Ticket non créé", "gray"),
}

st.set_page_config(page_title="MAINTiDOC", page_icon=":material/build:", layout="wide")

if "token" not in st.session_state:
    st.session_state.update(token=None, user=None, result=None)


def api(method: str, path: str, **kwargs) -> requests.Response:
    headers = {"Authorization": f"Bearer {st.session_state.token}"} if st.session_state.token else {}
    return requests.request(method, f"{API}{path}", headers=headers, timeout=kwargs.pop("timeout", 600), **kwargs)


@st.cache_data(ttl=600, max_entries=200, show_spinner=False)
def fetch_element_image(element_id: str, token: str) -> bytes | None:
    response = requests.get(f"{API}/elements/{element_id}/image", headers={"Authorization": f"Bearer {token}"},
                            timeout=30)
    return response.content if response.status_code == 200 else None


def show_error(response: requests.Response) -> None:
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    st.error(str(detail), title=f"Erreur {response.status_code}", icon=":material/error:")


# --------------------------------------------------------------------------------------
# Barre latérale : connexion et état
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.header("MAINTiDOC", divider="gray")
    if st.session_state.token is None:
        with st.form("login"):
            username = st.text_input("Identifiant", placeholder="tech_vent, tech_monit ou resp_maint", key="login_user")
            password = st.text_input("Mot de passe", type="password", key="login_password")
            if st.form_submit_button("Se connecter", icon=":material/login:", width="stretch"):
                try:
                    response = requests.post(f"{API}/auth/login", json={"username": username, "password": password},
                                             timeout=15)
                except requests.RequestException as error:
                    st.error(f"API injoignable : {error}")
                else:
                    if response.ok:
                        st.session_state.token = response.json()["access_token"]
                        st.session_state.user = response.json()["user"]
                        st.rerun()
                    else:
                        show_error(response)
        st.caption("Comptes fictifs de démonstration.")
    else:
        user = st.session_state.user
        st.markdown(f"**{user['display_name']}**")
        for group in user["groups"]:
            st.badge(group, icon=":material/group:", color="gray")
        if st.button("Se déconnecter", icon=":material/logout:", width="stretch"):
            st.session_state.update(token=None, user=None, result=None)
            st.rerun()
        status = api("GET", "/status", timeout=15)
        if status.ok:
            data = status.json()
            st.caption(f"Modèle : {data['vlm']} · reranker : {data['reranker_mode']}")
            manifest = data.get("manifest") or {}
            st.caption(f"Index : {manifest.get('index_version', 'absent')} · "
                       f"{'prêt' if data['index_ready'] else 'non indexé'}")
            if user["role"] == "responsable":
                job = data["index_job"]
                if job["running"]:
                    st.info(f"Indexation en cours : {job['progress']}", icon=":material/hourglass:")
                elif st.button("Indexer le corpus", icon=":material/database:", width="stretch"):
                    response = api("POST", "/index", timeout=15)
                    st.toast("Indexation lancée" if response.ok else response.text)
    st.divider()
    st.caption("Aide documentaire uniquement : MaintiDoc ne pilote aucun équipement, ne garantit pas de "
               "diagnostic et ne remplace ni les procédures de sécurité ni un technicien habilité.")

st.title("Assistant documentaire de maintenance")
if st.session_state.token is None:
    st.info("Connectez-vous dans le panneau latéral pour interroger la documentation.", icon=":material/lock:")
    st.stop()

view = st.segmented_control("Vue", ["Recherche (L2)", "Assistant", "Index des chunks"], default="Recherche (L2)",
                            key="view",
                            label_visibility="collapsed")

# --------------------------------------------------------------------------------------
# Inspection de l'index : où et comment les chunks sont stockés
# --------------------------------------------------------------------------------------
if view == "Index des chunks":
    status = api("GET", "/status", timeout=30)
    if not status.ok:
        show_error(status)
        st.stop()
    info = status.json()
    storage = info["storage"]
    st.subheader("Emplacements de stockage")
    st.table({"Élément": ["Chunks + vecteurs (Qdrant)", "Métadonnées SQL (documents, éléments)",
                          "Images dérivées (figures, pages, trames)", "Manifeste de l'index", "Historique MCP",
                          "Journal des exécutions"],
              "Emplacement": [storage["chunks_vectoriels"], storage["metadonnees_sql"], storage["images_derivees"],
                              storage["manifeste_index"], storage["historique_mcp"], storage["journal_executions"]]})
    counts = storage["collections"]
    row = st.container(horizontal=True)
    with row:
        st.metric("Chunks textuels (maintidoc_text)", counts.get("maintidoc_text", 0), border=True)
        st.metric("Éléments visuels (maintidoc_image)", counts.get("maintidoc_image", 0), border=True)
        st.metric("Modèle d'embedding", info["text_embedding_model"].split("/")[-1], border=True)
    job = info["index_job"]
    if job["running"]:
        st.info(f"Indexation en cours : {job['progress']}", icon=":material/hourglass:")
    elif job.get("last"):
        st.caption(f"Dernière indexation : {job['last']}")

    st.subheader("Parcourir les chunks")
    filters = st.container(horizontal=True, vertical_alignment="bottom")
    with filters:
        document_id = st.text_input("document_id (optionnel)", placeholder="02_fiche_symptomes_erreur_140_028")
        element_type = st.selectbox("Type d'élément", ["(tous)", "text", "table", "figure", "page_scan", "image",
                                                        "video_frame", "transcript"])
        limit = st.number_input("Nombre", min_value=5, max_value=200, value=30, step=5)
    params = {"limit": int(limit)}
    if document_id.strip():
        params["document_id"] = document_id.strip()
    if element_type != "(tous)":
        params["element_type"] = element_type
    response = api("GET", "/chunks", params=params, timeout=60)
    if not response.ok:
        show_error(response)
        st.stop()
    chunks = response.json()["chunks"]
    if not chunks:
        st.caption("Aucun chunk pour ces filtres (ou index vide / hors de vos groupes d'accès).")
    st.dataframe([{"element_id": c["element_id"], "type": c["element_type"], "page": c["page"],
                   "t (s)": c["start_s"], "langue": c["lang"], "équipements": ", ".join(c["equipement_ids"]),
                   "groupes": ", ".join(c["groupes"]), "caractères": len(c["text"]), "texte": c["text"][:300]}
                  for c in chunks], hide_index=True, alt="Chunks indexés dans Qdrant")
    for chunk in chunks[:10]:
        with st.expander(f"{chunk['element_id']} · {chunk['element_type']}", icon=":material/article:"):
            st.caption(f"{chunk['title']} · version {chunk['version']} · usage_test={chunk['usage_test']}")
            st.text(chunk["text"])
            if chunk.get("asset_key"):
                image = fetch_element_image(chunk["element_id"], st.session_state.token)
                if image:
                    st.image(image, alt=f"Image de l'élément {chunk['element_id']}")
    st.stop()

# --------------------------------------------------------------------------------------
# Page de test du livrable 2 : recherche multimodale (sans génération) + ouverture protégée
# --------------------------------------------------------------------------------------
TYPE_LABELS = {"text": "Passage", "table": "Tableau", "figure": "Figure", "page_scan": "Page scannée",
               "image": "Photo", "video_frame": "Trame vidéo", "transcript": "Transcription"}

if view == "Recherche (L2)":
    st.subheader("Recherche multimodale")
    st.caption("Le filtre de vos groupes d'accès est appliqué dans la requête Qdrant, avant la recherche.")
    with st.form("search"):
        question = st.text_area("Question", placeholder="Ex. : Comment remplacer le filtre à air de l'Astral 150 ?",
                                max_chars=2000)
        photo = st.file_uploader("Photo (facultatif)", type=["jpg", "jpeg", "png", "webp"])
        options = st.container(horizontal=True)
        with options:
            configuration = st.selectbox("Configuration", ["texte_images", "texte", "avancee"],
                                         format_func={"texte_images": "Texte + images (RRF)", "texte": "Texte seul",
                                                      "avancee": "Avancée (lexical + équipement + reranker)"}.get)
            top_k = st.number_input("Résultats", min_value=1, max_value=20, value=5)
        submitted = st.form_submit_button("Rechercher", icon=":material/search:", type="primary")
    if submitted and len(question.strip()) >= 3:
        files = {"photo": (photo.name, photo.getvalue(), photo.type)} if photo else None
        with st.spinner("Recherche en cours…"):
            response = api("POST", "/search", data={"question": question, "configuration": configuration,
                                                    "top_k": int(top_k)}, files=files)
        if not response.ok:
            show_error(response)
        else:
            st.session_state.search_result = response.json()
    search = st.session_state.get("search_result")
    if search:
        st.caption(f"{len(search['resultats'])} résultats · {search['duree_ms']} ms · canaux : "
                   + ", ".join(f"{k} ({v})" for k, v in search["canaux"].items()))
        if not search["resultats"]:
            st.info("Aucun élément accessible ne correspond à cette question.", icon=":material/search_off:")
        for res in search["resultats"]:
            with st.container(border=True):
                cols = st.columns([1, 3]) if res["miniature"] else [None, st.container()]
                if res["miniature"]:
                    image = fetch_element_image(res["element_id"], st.session_state.token)
                    if image:
                        cols[0].image(image, alt=f"Miniature de {res['element_id']}")
                with cols[1]:
                    st.markdown(f"**{res['rang']}. {res['titre'] or res['document_id']}**")
                    st.caption(f"{res['reference']} · {TYPE_LABELS.get(res['type_element'], res['type_element'])} · "
                               f"score {res['score']:.4f} · canaux : {', '.join(res['canaux'])}")
                    st.text(res["extrait"])

    st.subheader("Ouvrir une page source")
    st.caption("L'ouverture d'une page est refusée si le document n'appartient pas à vos groupes.")
    opener = st.container(horizontal=True, vertical_alignment="bottom")
    with opener:
        doc_id = st.text_input("document_id", placeholder="02_fiche_symptomes_erreur_140_028")
        page_no = st.number_input("Page", min_value=1, value=1)
        open_clicked = st.button("Ouvrir", icon=":material/open_in_new:")
    if open_clicked and doc_id.strip():
        response = api("GET", f"/documents/{doc_id.strip()}/pages/{int(page_no)}", timeout=60)
        if response.ok:
            st.image(response.content, alt=f"Page {int(page_no)} de {doc_id}")
        elif response.status_code == 403:
            st.error(response.json().get("detail", "Accès refusé."), title="Accès refusé (403)", icon=":material/block:")
        else:
            show_error(response)
    st.stop()

# --------------------------------------------------------------------------------------
# Question + photo
# --------------------------------------------------------------------------------------
with st.form("ask"):
    question = st.text_area("Question", height=100,
                            placeholder="Voici une photo du panneau de commande. Que signifie ce voyant orange ? "
                                        "Consulte les dernières interventions et prépare un ticket si nécessaire.")
    photo = st.file_uploader("Photographie (optionnelle)", type=["jpg", "jpeg", "png", "webp"])
    submitted = st.form_submit_button("Interroger", type="primary", icon=":material/search:")

if submitted:
    if len(question.strip()) < 3:
        st.warning("Saisissez une question.")
    else:
        files = {"image": (photo.name, photo.getvalue(), photo.type)} if photo else None
        with st.spinner("Analyse, recherche et vérification des sources…"):
            try:
                response = api("POST", "/ask", data={"question": question}, files=files)
            except requests.RequestException as error:
                st.error(f"API injoignable : {error}")
                response = None
        if response is not None:
            if response.ok:
                st.session_state.result = response.json()
            else:
                show_error(response)

result = st.session_state.result
if not result:
    st.stop()

# --------------------------------------------------------------------------------------
# Résultat
# --------------------------------------------------------------------------------------
label, color = STATUS_LABELS.get(result["status"], (result["status"], "gray"))
st.badge(label, color=color)
if result.get("answer"):
    with st.container(border=True):
        st.markdown(result["answer"])
if result.get("clarification_question"):
    st.warning(result["clarification_question"], title="Question de clarification", icon=":material/help:")
if result.get("ticket"):
    ticket = result["ticket"]
    note = " (ticket déjà existant, aucun doublon créé)" if ticket.get("duplicate") else ""
    st.success(f"{ticket['ticket_id']} – {ticket['title']}{note}", title="Ticket créé", icon=":material/task_alt:")

left, right = st.columns([3, 2])
with left:
    st.subheader("Sources citées")
    if not result["citations"]:
        st.caption("Aucune source citée.")
    for citation in result["citations"]:
        where = f"p. {citation['page']}" if citation.get("page") else (citation.get("timestamp") or "")
        with st.expander(f"{citation['document_id']} · {where}", icon=":material/description:"):
            st.caption(f"{citation.get('title', '')} — élément `{citation['element_id']}`")
            if citation.get("asset_key"):
                image = fetch_element_image(citation["element_id"], st.session_state.token)
                if image:
                    st.image(image, alt=f"Figure citée {citation['element_id']}")
    claims = result.get("claims") or []
    if claims:
        st.subheader("Affirmations et preuves")
        kinds = {"source": "Source", "visual": "Observation visuelle", "hypothesis": "Hypothèse"}
        st.dataframe([{"Type": kinds.get(c["kind"], c["kind"]), "Affirmation": c["text"],
                       "Extraits": ", ".join(c["evidence"]),
                       "Vérifiée": {True: "oui", False: "non", None: "—"}[c.get("supported")]} for c in claims],
                     hide_index=True, alt="Affirmations de la réponse avec leur statut de vérification")

with right:
    if result.get("visual_observations"):
        st.subheader("Observations sur la photo")
        for item in result["visual_observations"]:
            st.markdown(f"- {item}")
    if result.get("uncertainties"):
        st.subheader("Incertitudes")
        for item in result["uncertainties"]:
            st.markdown(f"- {item}")
    if result.get("equipment_history"):
        st.subheader("Historique (MCP)")
        st.dataframe(result["equipment_history"], hide_index=True, alt="Historique des interventions")

# --------------------------------------------------------------------------------------
# Approbation humaine du ticket : contenu exact, toute modification impose une nouvelle validation
# --------------------------------------------------------------------------------------
approval = result.get("approval")
if result["status"] == "awaiting_approval" and approval:
    st.subheader("Brouillon de ticket – validation requise")
    if approval.get("open_tickets"):
        st.warning(", ".join(f"{t['ticket_id']} {t['title']}" for t in approval["open_tickets"]),
                   title="Tickets déjà ouverts pour cet équipement", icon=":material/warning:")
    draft = approval["draft"]
    with st.form("approval"):
        st.text_input("Équipement", draft["equipment_id"], disabled=True)
        title = st.text_input("Titre", draft["title"])
        description = st.text_area("Description", draft["description"], height=180)
        priority = st.segmented_control("Priorité", ["basse", "normale", "haute"], default=draft["priority"])
        st.caption("L'approbation porte sur ce contenu exact. Si vous le modifiez, le nouveau contenu vous sera "
                   "présenté pour une nouvelle validation.")
        row = st.container(horizontal=True)
        with row:
            approve = st.form_submit_button("Approuver et créer", type="primary", icon=":material/check:")
            reject = st.form_submit_button("Refuser", icon=":material/close:")
    if approve or reject:
        edited = {"equipment_id": draft["equipment_id"], "title": title, "description": description,
                  "priority": priority or draft["priority"]}
        body = {"action": "reject"} if reject else {"action": "approve", "draft": edited}
        response = api("POST", f"/tickets/{approval['thread_id']}/decision", json=body)
        if response.ok:
            st.session_state.result = response.json()
            st.rerun()
        else:
            show_error(response)

with st.expander("Détails d'exécution", icon=":material/monitoring:"):
    st.json(result.get("run", {}))
