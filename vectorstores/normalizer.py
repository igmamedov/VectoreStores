import pymorphy3
from razdel import tokenize


class TextNormalizer:
    """
    Нормализация русского текста:
    - токенизация (razdel)
    - lowercase
    - лемматизация (pymorphy3)
    """

    def __init__(self):
        self.morph = pymorphy3.MorphAnalyzer()

    def normalize(self, text: str) -> list[str]:
        tokens = [t.text.lower() for t in tokenize(text)]
        lemmas = [self.morph.parse(tok)[0].normal_form for tok in tokens]
        return lemmas
