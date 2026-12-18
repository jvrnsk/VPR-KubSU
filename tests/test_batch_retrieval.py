
import torch

from src.retrieval import ImageRetriever


def test_batch_retrieval():
    # Создаём дескрипторы базы данных
    database_descriptors = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.7, 0.7, 0.0]
    ])

    # Создаём три дескриптора запросов
    query_descriptors = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ])

    retriever = ImageRetriever(database_descriptors)

    results = retriever.search_batch(
        query_descriptors,
        top_k=2
    )

    # Проверяем количество запросов
    assert len(results) == 3

    # Проверяем количество результатов для каждого запроса
    assert all(len(query_results) == 2 for query_results in results)

    # Проверяем, что первым найден правильный дескриптор
    expected_indices = [0, 1, 2]

    for query_results, expected_index in zip(results, expected_indices):
        assert query_results[0][0] == expected_index

    # Проверяем, что оценки сходства конечны
    for query_results in results:
        for index, score in query_results:
            assert 0 <= index < len(database_descriptors)
            assert torch.isfinite(torch.tensor(score))

    print("Batch retrieval test passed!")


if __name__ == "__main__":
    test_batch_retrieval()
