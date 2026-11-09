# Оценка ответов RAG-системы

Модель: `qwen3:4b-instruct`. Вопросов: 18 (12 по документу, 6 не по документу).

| метрика | значение |
|---|---|
| правильные ответы на вопросы по документу | 10/12 (83%) |
| ложные отказы (ответ есть, но система сказала «не найдено») | 0/12 |
| правильные отказы на вопросы не по документу | 6/6 (100%) |
| отказ на языке вопроса | 6/6 |
| среднее время ответа | 9.7 с |
| из них генерация LLM | 7.7 с |

## Ответы

| | вопрос | ответ | время, с |
|---|---|---|---|
| ✅ | Kto jest opiekunem koła naukowego Apple? | Miłosz Staszewski | 3.4 |
| ✅ | Kto jest opiekunem koła KASBIT? | Wiktor Ziętara | 13.6 |
| ✅ | Ile semestrów trwa realizacja technicznego projektu? | 3 semestrów. | 9.7 |
| ✅ | Jaka jest minimalna liczba stron pracy dyplomowej? | Minimalna liczba stron pracy dyplomowej to 60. | 12.4 |
| ✅ | Кто руководит научным кружком Apple? | Miłosz Staszewski | 15.1 |
| ✅ | What is the minimum number of pages of the thesis? | 60 | 13.0 |
| ❌ | Who are the authors of the paper? | Fatfouta, Naouress | 34.6 |
| ✅ | At which conference was the paper presented? | The 22nd International Conference on Engineering Design (ICED19) in Delft, The Netherlands. | 8.5 |
| ✅ | Where was the empirical study conducted? | In a French automotive company. | 4.4 |
| ✅ | What does QCTW stand for? | QCTW stands for Quality, Cost, Time, Weight. | 5.2 |
| ❌ | How many project meetings were observed? | Two project meetings were observed. | 3.4 |
| ✅ | Kim są autorzy artykułu? | Fatfouta, N., Stal-Le Cardinal, J., Royer, C. | 6.4 |
| ✅ | What simulation software was used? | Not found in the document. | 4.2 |
| ✅ | What is the capital of Australia? | Not found in the document. | 3.6 |
| ✅ | Сколько стоил автомобиль, который тестировали? | Не найдено в документе. | 4.2 |
| ✅ | Jaki jest przepis na pizzę? | Nie znaleziono w dokumencie. | 4.3 |
| ✅ | Ile kosztuje czesne na tych studiach? | Nie znaleziono w dokumencie. | 16.7 |
| ✅ | Кто победил на чемпионате мира по футболу? | Не найдено в документе. | 12.2 |
