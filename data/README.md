# Данные для экспериментов

## Классификация: Tic-Tac-Toe Endgame

David Aha (1991), *Tic-Tac-Toe Endgame*, UCI Machine Learning Repository, [DOI 10.24432/C5688J](https://doi.org/10.24432/C5688J), [карточка UCI](https://archive.ics.uci.edu/dataset/101/tic+tac+toe+endgame), [исходный CSV](https://archive.ics.uci.edu/static/public/101/data.csv), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). В `tic-tac-toe.csv` исходные заголовок, порядок строк и поля; окончания строк LF. SHA-256: `0b2ceb1c8cb0b062bc273e91f3130ba13dd8a7813b9728fc883e166ba4fbafb5`.

958 законченных позиций, 626 побед X и 332 остальные позиции. Каждая из девяти клеток кодируется тремя бинарными признаками (X, O, пусто). Для группового разделения вращения и отражения одной позиции имеют один ID; всего 138 групп. ID группы не входит в признаки. X всегда ходит первым. Целевая метка не используется при построении признаков или групп. Из-за порядка в исходном файле нельзя отделять тест простым последовательным отрезком.

## Регрессия: Hitters (зарплата бейсболистов)

[Страница набора ISLP](https://intro-stat-learning.github.io/ISLP/datasets/Hitters.html), [документация ISLR2](https://cran.r-project.org/web/packages/ISLR2/ISLR2.pdf). Исходные данные StatLib; по документации зарплаты взяты из *Sports Illustrated* за 20.04.1987, игровая статистика из *The 1987 Baseball Encyclopedia Update*. Цитата руководства: James, Witten, Hastie, Tibshirani и Taylor, *An Introduction to Statistical Learning with Applications in Python* (2023).

**Hitters не включён в Git/архив.** Лицензия пакета ISLR2 не трактуется как отдельное разрешение на перепубликацию исходного датасета. Для повторения замеров загрузи CSV напрямую у [авторов Python-версии](https://raw.githubusercontent.com/intro-stat-learning/ISLP/main/ISLP/data/Hitters.csv) на своём компьютере и сохрани под `data/hitters.local.csv`:

```sh
curl -fL https://raw.githubusercontent.com/intro-stat-learning/ISLP/main/ISLP/data/Hitters.csv -o data/hitters.local.csv
python -c "from pathlib import Path; import hashlib; p=Path('data/hitters.local.csv'); b=p.read_bytes().replace(bytes([13,10]),bytes([10])).rstrip(bytes([10]))+bytes([10]); assert hashlib.sha256(b).hexdigest()=='ebf7b9dff89366b0544fea09c0ac2df9abdbf5b4ce8d96651316c2c12793d952', 'unexpected official snapshot'; print('snapshot OK')"
python -m unittest discover -s tests -p test_data.py
```

Для расчётов взято 263 из 322 наблюдений: 59 неизвестных `Salary` отброшены, значения отсутствующих зарплат не имитируются. Цель — зарплата в тысячах долларов США на открытие сезона 1987 года. 16 числовых столбцов, 3 категориальных столбца по 2 бинарных признака (всего 22). `NewLeague` известна на начало 1987 года, поэтому используется для постановки прогноза на момент открытия сезона. При постановке прогноза на более раннюю дату её нужно удалить. Зарплата и возможный столбец имён игроков не используются как признаки. Результаты на 263 известных зарплатах нельзя переносить на игроков с неизвестной зарплатой без дополнительной проверки.
