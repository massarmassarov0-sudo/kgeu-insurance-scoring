# Скоринг риска в автостраховании

Курсовая работа по дисциплине «Инженерия систем искусственного интеллекта», тема 26
«Скоринг риска в страховании».

**Задача.** По параметрам полиса ОСАГО (возраст водителя, автомобиль, регион, бонус-малус)
оценить ожидаемую частоту страховых случаев и ожидаемый размер убытка, а по ним —
чистую страховую премию с диапазоном и объяснением факторов риска.

**Данные.** freMTPL2 (French Motor Third-Party Liability), 677 991 полис, CC0 —
подробно в [data/README.md](data/README.md).

**Модели.** Лестница сложности: константная частота → тарифная формула (GLM Пуассона) →
MLP с эмбеддингами → CANN (GLM + нейросетевая поправка) → CANN с PLE-кодированием чисел (итог); CatBoost — для сравнения.
Итоговая модель экспортируется в ONNX и обслуживается web-приложением на FastAPI + ONNX Runtime.

- Автор: Массаров Айнур, группа ПМ-2-23
- Руководитель: доц. Абдуллин А. И., кафедра цифровых систем и моделей, КГЭУ
- Версия: 0.1.0

## Состояние работы

| Этап | Статус |
|---|---|
| 1. Данные, очистка, разбиение, EDA | готово |
| 2. Baseline: константа, GLM Пуассона, CatBoost, GLM тяжести | готово |
| 3. Нейросети: MLP, CANN, эксперименты, ансамбль; E5 — PLE, уровень CatBoost | готово |
| 4. Оценка на тесте, анализ ошибок, SHAP, fairness | готово |
| 5. Экспорт в ONNX, эквивалентность, latency | готово |
| 6. Web-приложение, Docker, тесты | каркас |
| 7. Экономическая часть | — |

## Установка

Python 3.11–3.13.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Воспроизведение

```bash
python -m src.data --config configs/data.yaml   # загрузка, очистка, разбиение
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb   # EDA
python -m src.baseline --config configs/baseline.yaml   # baseline-модели (или notebooks/02_baseline.ipynb)
python -m src.train --config configs/train.yaml         # нейросети, 18 конфигураций × 3 seed (или notebooks/03_experiments.ipynb)
python -m src.train --only E5_cann_dropout02 E5_cann_ple16 E5_cann_ple32_optuna1 E5_mlp_ple E5_cann_ple   # только E5
python -m src.evaluate --config configs/evaluate.yaml   # итоговая оценка на test (или notebooks/04_evaluation.ipynb)
python -m src.export_onnx --config configs/export.yaml  # экспорт в ONNX, эквивалентность, latency (или notebooks/05_onnx.ipynb)
python -m src.app                                     # демонстрация в терминале: полисы test → прогноз → факт, сравнение по группам
python -m src.inference --age 70 --bm 76              # прогноз для своего полиса
pytest                                          # автотесты
```

## Web-приложение

```bash
docker compose up --build
```

Сервис доступен на <http://localhost:8000>, состояние — <http://localhost:8000/health>,
документация API — <http://localhost:8000/docs>.

```bash
curl http://localhost:8000/health
```

## Структура

```
configs/      конфигурации данных и экспериментов (YAML)
data/         описание данных; сами данные скачиваются скриптом
notebooks/    01_eda, 02_baseline, 03_experiments, 04_evaluation, 05_onnx
src/          data, model, train, evaluate, export_onnx, inference, app, api
models/       веса, ONNX-модель, model card
web/          интерфейс
tests/        автотесты
reports/      метрики, графики, отчёт, презентация
```

## Ограничения

См. раздел «Известные ограничения» в [data/README.md](data/README.md); будет дополнено по результатам оценки модели.
