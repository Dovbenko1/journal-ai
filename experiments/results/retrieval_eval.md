# Оценка качества поиска

Вопросов: 34 (en: 13, pl: 16, ru: 5). Кандидатов для reranker: 20, в контекст LLM: 5.

| chunk_size | overlap | метод | фрагментов | Hit@1 | Hit@3 | Hit@5 | MRR@5 | время, с |
|---|---|---|---|---|---|---|---|---|
| 500 | 0 | semantic | 100 | 0.71 | 0.82 | 0.85 | 0.772 | 0.04 |
| 500 | 0 | hybrid | 100 | 0.74 | 0.85 | 0.85 | 0.789 | 0.05 |
| 500 | 0 | semantic + reranker | 100 | 0.82 | 0.85 | 0.88 | 0.846 | 1.29 |
| 500 | 0 | hybrid + reranker | 100 | 0.85 | 0.91 | 0.97 | 0.892 | 1.25 |
| 500 | 200 | semantic | 140 | 0.76 | 0.79 | 0.82 | 0.787 | 0.03 |
| 500 | 200 | hybrid | 140 | 0.71 | 0.79 | 0.88 | 0.767 | 0.04 |
| 500 | 200 | semantic + reranker | 140 | 0.82 | 0.85 | 0.85 | 0.833 | 1.09 |
| 500 | 200 | hybrid + reranker | 140 | 0.91 | 0.94 | 0.94 | 0.922 | 1.10 |
| 1000 | 0 | semantic | 62 | 0.68 | 0.79 | 0.85 | 0.744 | 0.03 |
| 1000 | 0 | hybrid | 62 | 0.71 | 0.82 | 0.85 | 0.767 | 0.04 |
| 1000 | 0 | semantic + reranker | 62 | 0.94 | 0.97 | 1.00 | 0.962 | 1.81 |
| 1000 | 0 | hybrid + reranker | 62 | 0.94 | 0.97 | 1.00 | 0.962 | 1.82 |
| 1000 | 200 | semantic | 69 | 0.62 | 0.79 | 0.82 | 0.707 | 0.03 |
| 1000 | 200 | hybrid | 69 | 0.68 | 0.85 | 0.85 | 0.745 | 0.04 |
| 1000 | 200 | semantic + reranker | 69 | 0.88 | 0.94 | 0.97 | 0.918 | 1.80 |
| 1000 | 200 | hybrid + reranker | 69 | 0.88 | 0.97 | 1.00 | 0.927 | 1.80 |
| 1500 | 0 | semantic | 54 | 0.68 | 0.82 | 0.85 | 0.748 | 0.03 |
| 1500 | 0 | hybrid | 54 | 0.71 | 0.85 | 0.94 | 0.787 | 0.04 |
| 1500 | 0 | semantic + reranker | 54 | 0.88 | 0.97 | 1.00 | 0.927 | 2.32 |
| 1500 | 0 | hybrid + reranker | 54 | 0.88 | 0.97 | 1.00 | 0.927 | 2.33 |
| 1500 | 200 | semantic | 55 | 0.68 | 0.82 | 0.82 | 0.740 | 0.04 |
| 1500 | 200 | hybrid | 55 | 0.71 | 0.85 | 0.91 | 0.783 | 0.04 |
| 1500 | 200 | semantic + reranker | 55 | 0.91 | 0.97 | 1.00 | 0.947 | 2.52 |
| 1500 | 200 | hybrid + reranker | 55 | 0.91 | 0.97 | 1.00 | 0.947 | 2.48 |

Лучшая конфигурация по MRR@5: chunk_size=1000, overlap=0, semantic + reranker (MRR@5=0.962, Hit@1=0.94).

## Hit@1 по языкам вопроса

| chunk_size | overlap | метод | en | pl | ru |
|---|---|---|---|---|---|
| 500 | 0 | semantic | 0.46 | 0.81 | 1.00 |
| 500 | 0 | hybrid | 0.54 | 0.81 | 1.00 |
| 500 | 0 | semantic + reranker | 0.77 | 0.88 | 0.80 |
| 500 | 0 | hybrid + reranker | 0.77 | 0.94 | 0.80 |
| 500 | 200 | semantic | 0.62 | 0.81 | 1.00 |
| 500 | 200 | hybrid | 0.46 | 0.81 | 1.00 |
| 500 | 200 | semantic + reranker | 0.77 | 0.88 | 0.80 |
| 500 | 200 | hybrid + reranker | 0.92 | 0.94 | 0.80 |
| 1000 | 0 | semantic | 0.38 | 0.81 | 1.00 |
| 1000 | 0 | hybrid | 0.46 | 0.81 | 1.00 |
| 1000 | 0 | semantic + reranker | 0.92 | 1.00 | 0.80 |
| 1000 | 0 | hybrid + reranker | 0.92 | 1.00 | 0.80 |
| 1000 | 200 | semantic | 0.31 | 0.81 | 0.80 |
| 1000 | 200 | hybrid | 0.46 | 0.81 | 0.80 |
| 1000 | 200 | semantic + reranker | 0.85 | 0.94 | 0.80 |
| 1000 | 200 | hybrid + reranker | 0.85 | 0.94 | 0.80 |
| 1500 | 0 | semantic | 0.46 | 0.81 | 0.80 |
| 1500 | 0 | hybrid | 0.54 | 0.81 | 0.80 |
| 1500 | 0 | semantic + reranker | 0.85 | 0.94 | 0.80 |
| 1500 | 0 | hybrid + reranker | 0.85 | 0.94 | 0.80 |
| 1500 | 200 | semantic | 0.38 | 0.81 | 1.00 |
| 1500 | 200 | hybrid | 0.46 | 0.81 | 1.00 |
| 1500 | 200 | semantic + reranker | 0.85 | 1.00 | 0.80 |
| 1500 | 200 | hybrid + reranker | 0.85 | 1.00 | 0.80 |

## Вопросы для лучшего размера фрагмента (chunk=1000, overlap=0)

Страница первого результата; ✅ — правильная страница.

| вопрос | ожидаемые страницы | semantic | hybrid | semantic + reranker | hybrid + reranker |
|---|---|---|---|---|---|
| Kto jest opiekunem koła naukowego Apple? | 8 | 8 ✅ | 8 ✅ | 8 ✅ | 8 ✅ |
| Kto jest opiekunem koła KASBIT? | 3 | 3 ✅ | 3 ✅ | 3 ✅ | 3 ✅ |
| Kto prowadzi koło SAP-Port? | 4 | 4 ✅ | 4 ✅ | 4 ✅ | 4 ✅ |
| Jaki jest adres e-mail opiekuna koła SafeITNet? | 5 | 5 ✅ | 5 ✅ | 5 ✅ | 5 ✅ |
| Kto jest opiekunem koła Nowoczesne Technologie komunikacyjne? | 6 | 6 ✅ | 6 ✅ | 6 ✅ | 6 ✅ |
| Kto jest opiekunem Akademii Cisco? | 7 | 7 ✅ | 7 ✅ | 7 ✅ | 7 ✅ |
| Ile semestrów trwa realizacja technicznego projektu? | 13 | 13 ✅ | 13 ✅ | 13 ✅ | 13 ✅ |
| Co trzeba przygotować w pierwszym semestrze projektu? | 13 | 13 ✅ | 13 ✅ | 13 ✅ | 13 ✅ |
| Jaka jest minimalna liczba stron pracy dyplomowej? | 18 | 18 ✅ | 18 ✅ | 18 ✅ | 18 ✅ |
| Jaki charakter może mieć praca inżynierska? | 17 | 17 ✅ | 17 ✅ | 17 ✅ | 17 ✅ |
| Jakie elementy zawiera układ pracy poza rozdziałami? | 20 | 20 ✅ | 20 ✅ | 20 ✅ | 20 ✅ |
| Gdzie są dostępne zasoby wirtualnych laboratoriów? | 9 | 9 ✅ | 9 ✅ | 9 ✅ | 9 ✅ |
| Na jakiej podstawie jest zaliczenie w trzecim semestrze? | 11 | 11 ✅ | 11 ✅ | 11 ✅ | 11 ✅ |
| Jaki powinien być rezultat pracy inżynierskiej? | 15 | 17 ❌ | 14 ❌ | 15 ✅ | 15 ✅ |
| Jaki jest kontakt do prowadzącego zajęcia? | 2 | 18 ❌ | 18 ❌ | 2 ✅ | 2 ✅ |
| Кто руководит научным кружком Apple? | 8 | 8 ✅ | 8 ✅ | 8 ✅ | 8 ✅ |
| Сколько страниц минимум должна иметь дипломная работа? | 18 | 18 ✅ | 18 ✅ | 18 ✅ | 18 ✅ |
| Что нужно сделать во втором семестре? | 13 | 13 ✅ | 13 ✅ | 20 ❌ | 20 ❌ |
| What is the minimum number of pages of the thesis? | 18 | 20 ❌ | 20 ❌ | 18 ✅ | 18 ✅ |
| Who supervises the KN SafeITNet club? | 5 | 5 ✅ | 5 ✅ | 5 ✅ | 5 ✅ |
| Who are the authors of the paper? | 1 | 9 ❌ | 9 ❌ | 1 ✅ | 1 ✅ |
| At which conference was the paper presented? | 1 | 5 ❌ | 9 ❌ | 1 ✅ | 1 ✅ |
| Where was the empirical study conducted? | 1, 2 | 3 ❌ | 9 ❌ | 1 ✅ | 1 ✅ |
| What research methodology was used? | 3 | 3 ✅ | 3 ✅ | 3 ✅ | 3 ✅ |
| How was the data collected? | 3 | 10 ❌ | 6 ❌ | 3 ✅ | 3 ✅ |
| What is Preliminary Hazard Analysis used for? | 4 | 10 ❌ | 4 ✅ | 4 ✅ | 4 ✅ |
| Into which categories are the team-level observations classified? | 6 | 6 ✅ | 6 ✅ | 6 ✅ | 6 ✅ |
| What is intrinsic induction? | 8 | 8 ✅ | 8 ✅ | 8 ✅ | 8 ✅ |
| What risks were expressed by the interviewees? | 9 | 9 ✅ | 9 ✅ | 9 ✅ | 9 ✅ |
| What does QCTW stand for? | 9 | 4 ❌ | 8 ❌ | 8 ❌ | 8 ❌ |
| What are the main challenges identified in the study? | 10 | 9 ❌ | 9 ❌ | 10 ✅ | 10 ✅ |
| Какие риски назвали опрошенные аналитики? | 9 | 9 ✅ | 9 ✅ | 9 ✅ | 9 ✅ |
| Какая методология исследования использовалась? | 3 | 3 ✅ | 3 ✅ | 3 ✅ | 3 ✅ |
| Kim są autorzy artykułu? | 1 | 3 ❌ | 3 ❌ | 1 ✅ | 1 ✅ |
