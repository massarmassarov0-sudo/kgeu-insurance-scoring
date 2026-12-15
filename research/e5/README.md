# E5 — временная песочница: можно ли догнать CatBoost нейросетью

Код `src/` не меняется, отсюда он только импортируется. Сравнение идёт только на validation.
Когда выберем решение, перенесём его в `src/`, `configs/train.yaml` и ноутбук 03, а эту папку удалим.

Ориентиры на validation: GLM 0,24161 · итоговая модель (3 CANN) 0,23873 · CatBoost 0,23669.

| Группа | Что проверяем | Запусков |
|---|---|---|
| `ensemble` | итоговая CANN × 20 seed: насколько помогает ансамбль больше 3 | 20 |
| `reg` | dropout, weight decay, широкая сеть, cosine + меньший шаг | 4 × 3 |
| `ple` | эмбеддинги числовых признаков (возраст, BM и т. д. → интервалы) | 4 × 3 |
| `extra` | вокруг победителя: границы интервалов по дереву (32/64), без формулы, формула заморожена | 4 × 3 |
| `optuna2` | второй круг вокруг победителя, 2 seed на вариант | 30 × 2 |
| `optuna` | автоматический подбор (pip install optuna), 1 seed на вариант | 40 |
| `final` | лучшая конфигурация × 10 seed | 10 |

Запуск из корня репозитория:

    python -m research.e5.e5 --group ensemble
    python -m research.e5.e5 --group reg
    python -m research.e5.e5 --group ple
    python -m research.e5.e5 --group optuna --trials 40
    python -m research.e5.e5 --group final              # берёт results/optuna_best.json
    python -m research.e5.e5 --group final --final-spec research/e5/results/specs/ple16.json
    python -m research.e5.e5 --report                   # пересобрать сводку

Результаты в `results/`: `runs.csv` (каждый запуск, плюс `gap_train_val` — разрыв train/val на выбранной эпохе),
`summary.csv`, `ensembles.csv`, `ensemble_size.csv`, `curves.png`, `history/`, `specs/`.
