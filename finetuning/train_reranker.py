"""Affinage du petit reranker multilingue (cross-encoder mMiniLM, §5) – boucle PyTorch explicite.

    python finetuning/train_reranker.py --epochs 2 --batch-size 16
    → data/models/reranker_adapted  (puis MAINTIDOC_RERANKER_MODE=adapted
                                      MAINTIDOC_RERANKER_ADAPTED_PATH=data/models/reranker_adapted)

Objectif : entropie croisée binaire, (question, positif)=1 et (question, négatif difficile)=0.
Sélection du meilleur epoch sur l'ensemble de validation (précision par paires).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from sentence_transformers import CrossEncoder  # noqa: E402

from maintidoc.config import get_settings  # noqa: E402
from maintidoc.tracking import log_run  # noqa: E402


def load(split: str, only_verified: bool) -> list[dict]:
    path = get_settings().data_dir / "finetune" / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r.get("verified") or not only_verified]


@torch.no_grad()
def pairwise_accuracy(model: CrossEncoder, rows: list[dict]) -> float:
    if not rows:
        return 0.0
    pos = model.predict([(r["query"], r["positive"]) for r in rows], batch_size=32, show_progress_bar=False)
    neg = model.predict([(r["query"], r["negative"]) for r in rows], batch_size=32, show_progress_bar=False)
    return float((pos > neg).mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--only-verified", action="store_true")
    parser.add_argument("--output", default=str(get_settings().data_dir / "models" / "reranker_adapted"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(0)
    random.seed(0)

    settings = get_settings()
    train, val = load("train", args.only_verified), load("val", args.only_verified)
    if not train:
        sys.exit("Jeu d'entraînement vide : lancer finetuning/build_dataset.py (et vérifier les exemples).")
    model = CrossEncoder(settings.reranker_model, num_labels=1, max_length=384, device=settings.device)
    baseline = pairwise_accuracy(model, val)
    print(f"Validation – reranker d'origine : {baseline:.3f}", flush=True)

    hf_model, tokenizer = model.model, model.tokenizer
    optimizer = torch.optim.AdamW(hf_model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    pairs = [(r["query"], r["positive"], 1.0) for r in train] + [(r["query"], r["negative"], 0.0) for r in train]
    best, history, started = baseline, [], time.time()
    for epoch in range(1, args.epochs + 1):
        hf_model.train()
        random.shuffle(pairs)
        total = 0.0
        for start in range(0, len(pairs), args.batch_size):
            batch = pairs[start:start + args.batch_size]
            features = tokenizer([b[0] for b in batch], [b[1] for b in batch], padding=True, truncation=True,
                                 max_length=384, return_tensors="pt").to(hf_model.device)
            logits = hf_model(**features).logits.view(-1)
            loss = loss_fn(logits, torch.tensor([b[2] for b in batch], device=logits.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(hf_model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            total += loss.item() * len(batch)
        hf_model.eval()
        accuracy = pairwise_accuracy(model, val)
        history.append({"epoch": epoch, "loss": round(total / len(pairs), 4), "val_pairwise_acc": round(accuracy, 4)})
        print(history[-1], flush=True)
        if accuracy >= best:
            best = accuracy
            model.save(args.output)
    summary = {"baseline_val_acc": round(baseline, 4), "best_val_acc": round(best, 4), "train_examples": len(train),
               "val_examples": len(val), "epochs": args.epochs, "duration_s": round(time.time() - started, 1),
               "saved": best > baseline, "output": args.output}
    if best <= baseline:
        print("Aucune amélioration sur la validation : le modèle d'origine est conservé (résultat à rapporter).")
    log_run("reranker_finetune", metrics={k: v for k, v in summary.items() if isinstance(v, (int, float))},
            params={"base_model": settings.reranker_model, "lr": args.lr, "batch_size": args.batch_size})
    print(json.dumps({**summary, "history": history}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
