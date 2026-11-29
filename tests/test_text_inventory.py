from pathlib import Path

from maintidoc.config import get_settings
from maintidoc.ingestion.inventory import load_inventory
from maintidoc.ingestion.text import chunk_text, clean_text, detect_language


def test_chunk_respects_size_and_overlap():
    text = "\n\n".join(f"Étape {i}. Vérifier le raccord numéro {i} du circuit patient avant mise en service."
                       for i in range(60))
    chunks = chunk_text(text, chunk_size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c in chunks)
    # chevauchement : la fin d'un passage réapparaît au début du suivant
    assert any(chunks[i][-20:].split()[-1] in chunks[i + 1][:80] for i in range(len(chunks) - 1))


def test_chunk_handles_huge_sentence_and_empty():
    assert chunk_text("") == []
    chunks = chunk_text("x" * 2500, chunk_size=1000, overlap=100)
    assert all(len(c) <= 1000 for c in chunks) and "".join(chunks).count("x") >= 2500


def test_clean_text_joins_hyphenation():
    assert clean_text("main-\ntenance  préven­tive") == "maintenance préventive"


def test_detect_language():
    assert detect_language("Remplacer le filtre de la machine avant la mise en service pour les patients.") == "fr"
    assert detect_language("Replace the filter of the device before use and check that the alarm is off.") == "en"


def test_inventory_matches_corpus_one_to_one():
    inventory = load_inventory()
    corpus = get_settings().corpus_dir
    files = {inventory.relative(p) for p in inventory.iter_files()}
    assert files == set(inventory.by_path), "chaque fichier doit figurer dans l'inventaire, et inversement"
    assert all(meta.groupes for meta in inventory.by_id.values())
    assert all((corpus / meta.fichier).exists() for meta in inventory.by_id.values())


def test_inventory_contains_test_documents():
    usages = [m.usage_test for m in load_inventory().by_id.values()]
    assert usages.count("contradictoire") >= 2
    assert usages.count("injection") >= 1


def test_unknown_file_gets_derived_restrictive_metadata(tmp_path):
    inventory = load_inventory()
    fake = inventory.corpus_dir / "documents" / "famille_2" / "inconnu.pdf"
    meta = inventory.meta_for(Path(fake))
    assert not meta.in_inventory
    assert meta.groupes == ["techniciens_monitoring", "responsables"]
