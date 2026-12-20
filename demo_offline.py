"""Baseline de texto treinada localmente com dados inventados; não é BERT."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import re

TRAINING = {
    "rotina": ("rotina manutenção agenda", "agenda revisão rotina", "manutenção rotina planejamento"),
    "suporte": ("suporte erro chamado", "falha chamado suporte", "erro suporte atendimento"),
}
EVALUATION = (("agenda rotina", "rotina"), ("erro chamado", "suporte"),
              ("planejamento revisão", "rotina"), ("falha atendimento", "suporte"))


def tokens(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.casefold())


class Baseline:
    """Naive Bayes multinomial com suavização de Laplace e abstenção em empate."""

    def __init__(self) -> None:
        self.counts = {label: Counter(word for item in documents for word in tokens(item))
                       for label, documents in TRAINING.items()}
        self.vocabulary = set().union(*(counts.keys() for counts in self.counts.values()))
        self.size = {label: sum(counts.values()) for label, counts in self.counts.items()}

    def predict(self, text: str) -> str | None:
        known = [word for word in tokens(text) if word in self.vocabulary]
        if not known:
            return None
        scores = {label: math.log(len(TRAINING[label]) / sum(map(len, TRAINING.values()))) +
                  sum(math.log((counts[word] + 1) / (self.size[label] + len(self.vocabulary)))
                      for word in known) for label, counts in self.counts.items()}
        ranked = sorted(scores, key=scores.get, reverse=True)
        return None if math.isclose(scores[ranked[0]], scores[ranked[1]]) else ranked[0]

    def evaluate(self) -> dict[str, int]:
        outcomes = [(self.predict(text), expected) for text, expected in EVALUATION]
        return {
            "amostras_sinteticas": len(outcomes),
            "acertos": sum(predicted == expected for predicted, expected in outcomes),
            "abstencoes": sum(predicted is None for predicted, _ in outcomes),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="Texto fictício curto e sem dados pessoais.")
    args = parser.parse_args()
    model = Baseline()
    result: dict[str, str | int | None] = {"modo": "baseline_sintetico_offline"}
    if args.text is None:
        result.update(model.evaluate())
    elif len(args.text) > 500:
        parser.error("a amostra deve ter até 500 caracteres")
    else:
        result["classe"] = model.predict(args.text)
        result["estado"] = "classificado" if result["classe"] else "dados_insuficientes"
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
