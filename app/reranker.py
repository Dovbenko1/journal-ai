from sentence_transformers import CrossEncoder


# Многоязычная модель (обучена на mMARCO): подходит для русских,
# польских и английских документов, в отличие от англоязычной
# cross-encoder/ms-marco-MiniLM-L-6-v2.
DEFAULT_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class Reranker:
    """
    Переранжирует найденные фрагменты с помощью cross-encoder.

    Bi-encoder (embeddings) быстро отбирает кандидатов, а cross-encoder
    оценивает каждую пару (вопрос, фрагмент) целиком и точнее
    определяет, какой фрагмент действительно отвечает на вопрос.
    """

    def __init__(self, model_name=DEFAULT_MODEL_NAME, model=None):
        self.model_name = model_name
        self._model = model

    @property
    def model(self):
        # Модель загружается при первом использовании,
        # чтобы импорт приложения (и тесты) не ждали загрузки.
        if self._model is None:
            self._model = CrossEncoder(self.model_name)

        return self._model

    def rerank(self, query, results, top_k=5):
        if not results:
            return []

        pairs = [
            (query, result["text"])
            for result in results
        ]

        scores = self.model.predict(pairs)

        reranked = []

        for result, score in zip(results, scores):
            item = dict(result)
            item["rerank_score"] = float(score)
            reranked.append(item)

        reranked.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        return reranked[:top_k]
