from app.semantic_search import cosine_similarity


def test_identical_vectors_have_similarity_one():
    vector = [1, 0, 0]

    result = cosine_similarity(vector, vector)

    assert result == 1.0


def test_different_vectors_have_lower_similarity():
    vector_a = [1, 0, 0]
    vector_b = [0, 1, 0]

    result = cosine_similarity(vector_a, vector_b)

    assert result == 0.0