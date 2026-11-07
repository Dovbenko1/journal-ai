from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class EmbeddingService:
    def __init__(self, model_name=MODEL_NAME):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        # Модель загружается при первом использовании,
        # чтобы импорт приложения (и тесты) не ждали загрузки.
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)

        return self._model

    def encode(self, text: str):
        return self.model.encode(text)

    def encode_many(self, texts: list[str]):
        return self.model.encode(texts)
