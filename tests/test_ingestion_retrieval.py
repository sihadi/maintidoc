from maintidoc.config import get_settings
from maintidoc.indexation import pipeline
from maintidoc.indexation.index import VectorIndex
from maintidoc.ingestion.extractors import extract
from maintidoc.ingestion.inventory import load_inventory
from maintidoc.recherche.retriever import MultimodalRetriever, reciprocal_rank_fusion
from maintidoc.security import get_user

FILTER_V1 = "documents/famille_1/synthetique/SYN_proc_filtre_ventilation_v1.pdf"
SPO2 = "documents/famille_2/synthetique/SYN_fiche_controle_capteur_SpO2_Radical7.pdf"


def _index(files, fake_text_encoder, fake_clip, monkeypatch):
    monkeypatch.setattr(pipeline, "get_text_encoder", lambda: fake_text_encoder)
    monkeypatch.setattr(pipeline, "get_clip_encoder", lambda: fake_clip)
    get_settings().transcribe_videos = False
    corpus = get_settings().corpus_dir
    return pipeline.Indexer().run([corpus / f for f in files])


def test_pdf_elements_have_full_provenance():
    inventory = load_inventory()
    path = get_settings().corpus_dir / FILTER_V1
    elements = list(extract(path, inventory.meta_for(path)))
    assert elements and len({e.element_id for e in elements}) == len(elements)
    first = elements[0]
    assert first.document_id == "syn_proc_filtre_ventilation_v1"
    assert first.page == 1 and first.version.startswith("v1.0")
    assert first.equipement_ids == ["TRILOGY-EVO-01"]
    assert "techniciens_ventilation" in first.groupes
    assert first.element_id.startswith("syn_proc_filtre_ventilation_v1:p1:")
    # identifiants stables d'une extraction à l'autre
    assert [e.element_id for e in extract(path, inventory.meta_for(path))] == [e.element_id for e in elements]


def test_standalone_image_is_kept_as_visual_element():
    inventory = load_inventory()
    path = next(p for p in inventory.iter_files() if p.suffix.lower() == ".jpg")
    (element,) = extract(path, inventory.meta_for(path))
    assert element.element_type == "image" and element.asset_key and element.text.startswith("Photo")


def test_rrf_rewards_agreement():
    scores = reciprocal_rank_fusion({"a": ["x", "y", "z"], "b": ["y", "x"]}, k=60)
    assert max(scores, key=scores.get) in {"x", "y"} and scores["z"] < scores["y"]


def test_access_filter_applied_inside_search(fake_text_encoder, fake_clip, monkeypatch):
    summary = _index([FILTER_V1, SPO2], fake_text_encoder, fake_clip, monkeypatch)
    assert summary["errors"] == [] and summary["collections"]["maintidoc_text"] > 0
    retriever = MultimodalRetriever(VectorIndex(), fake_text_encoder, fake_clip, reranker=None)

    vent = retriever.search("remplacement du filtre d'entrée d'air", get_user("tech_vent"))
    monit = retriever.search("remplacement du filtre d'entrée d'air", get_user("tech_monit"))
    assert {e.element.document_id for e in vent.evidence} == {"syn_proc_filtre_ventilation_v1"}
    assert all(e.element.document_id != "syn_proc_filtre_ventilation_v1" for e in monit.evidence)
    assert all("techniciens_monitoring" in e.element.groupes for e in monit.evidence)


def test_equipment_detection_restricts_extra_channel(fake_text_encoder, fake_clip, monkeypatch):
    _index([FILTER_V1, SPO2], fake_text_encoder, fake_clip, monkeypatch)
    retriever = MultimodalRetriever(VectorIndex(), fake_text_encoder, fake_clip, reranker=None)
    result = retriever.search("capteur SpO2 du Radical-7 : contrôle du câble", get_user("resp_maint"))
    assert result.equipment_ids == ["RADICAL7-01"]
    assert "dense_eq" in result.channels
    assert result.evidence[0].element.document_id == "syn_fiche_controle_capteur_spo2_radical7"


def test_changing_embedding_model_uses_a_new_collection(monkeypatch):
    monkeypatch.setattr(get_settings(), "text_embedding_model",
                        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    first = VectorIndex()
    first.ensure_collections(384, 16)
    monkeypatch.setattr(get_settings(), "text_embedding_model", "BAAI/bge-m3")
    second = VectorIndex()
    assert second.text_collection != first.text_collection and second.text_collection.endswith("bge_m3")
    second.ensure_collections(1024, 16)  # aucune collision de dimension
    from maintidoc.schemas import Element

    el = Element(element_id="d:p1:t0", document_id="d", element_type="text", text="x", groupes=["g"])
    second.upsert(second.text_collection, [el], [[0.1] * 1024])
    assert second.counts()["maintidoc_text"] == 1


def test_resume_skips_only_completed_files_and_redoes_interrupted_ones(fake_text_encoder, fake_clip, monkeypatch):
    import os

    from maintidoc.storage import clear_indexed, completed_documents

    monkeypatch.setattr(pipeline, "get_text_encoder", lambda: fake_text_encoder)
    monkeypatch.setattr(pipeline, "get_clip_encoder", lambda: fake_clip)
    get_settings().transcribe_videos = False
    corpus = get_settings().corpus_dir
    files = [corpus / FILTER_V1, corpus / SPO2]
    indexer = pipeline.Indexer()
    indexer.run(files)
    done = completed_documents(indexer.index.text_collection)
    assert set(done) == {"syn_proc_filtre_ventilation_v1", "syn_fiche_controle_capteur_spo2_radical7"}
    assert all(row.text_points == indexer.count_points(doc) for doc, row in done.items())

    # Fichier complet : ignoré à la reprise.
    summary = indexer.run(files, resume=True)
    assert summary["skipped_already_indexed"] == 2

    # Interruption simulée : des points existent mais pas de marqueur -> refait entièrement.
    clear_indexed("syn_proc_filtre_ventilation_v1", indexer.index.text_collection)
    summary = indexer.run(files, resume=True)
    assert summary["skipped_already_indexed"] == 1
    assert "syn_proc_filtre_ventilation_v1" in completed_documents(indexer.index.text_collection)

    # Fichier modifié (signature différente) -> refait.
    original = os.stat(files[1])
    os.utime(files[1], (original.st_atime, original.st_mtime + 10))
    try:
        assert indexer.run(files, resume=True)["skipped_already_indexed"] == 1
    finally:
        os.utime(files[1], (original.st_atime, original.st_mtime))


def test_reindexing_is_idempotent(fake_text_encoder, fake_clip, monkeypatch):
    first = _index([FILTER_V1], fake_text_encoder, fake_clip, monkeypatch)["collections"]
    second = _index([FILTER_V1], fake_text_encoder, fake_clip, monkeypatch)["collections"]
    assert first == second
