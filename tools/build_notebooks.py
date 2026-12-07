"""Build original notebooks and optionally execute and embed their outputs."""
from __future__ import annotations

import argparse
import base64
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABS = [
    ("knn", "K ближайших соседей", "Сравнить равные веса соседей с обратными расстояниями и проверить, как масштабирование меняет геометрию признаков.", "Расстояние Евклида. Для класса голосуют соседи; для зарплаты берётся среднее или взвешенное среднее.", "linear_neighbors.py"),
    ("linear", "Логистическая и линейная регрессии", "Проверить регуляризацию и масштабирование. Логистическая модель решает классификацию, линейная предсказывает число.", "Логистическая модель оценивает вероятность класса. Линейная минимизирует сумму квадратов ошибок; L2 штрафует коэффициенты, но не свободный член.", "linear_neighbors.py"),
    ("tree", "Решающее дерево CART", "Проверить, защищают ли ограничения глубины и размера листа от переобучения.", "Дерево ищет порог, который сильнее снижает Gini или сумму квадратов ошибок. Лист хранит распределение классов или среднюю цель.", "tree_models.py"),
    ("forest", "Случайный лес", "Проверить влияние числа деревьев и размера случайного набора признаков на разброс и качество.", "Деревья учатся на выборках с возвращением; признаки случайно выбираются для узла. Предсказания деревьев усредняются.", "tree_models.py"),
    ("boost", "Градиентный бустинг", "Проверить, как число деревьев, глубина и шаг обучения влияют на качество последовательной модели.", "Для регрессии деревья приближают остатки. Для бинарной классификации они приближают отрицательный градиент логистической потери.", "boost_models.py"),
]
BOOT = """from pathlib import Path
import sys

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / 'src' / 'experiment.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
"""
LABELS = """labels = {
    'sklearn_default': 'sklearn · базовый',
    'sklearn_tuned': 'sklearn · подбор',
    'original_default': 'NumPy · базовый',
    'original_tuned': 'NumPy · подбор',
}
"""
TABLE = """
def metrics_line(row):
    return ' | '.join(f'{name}={value:.4f}' for name, value in row['metrics'].items())

for task, part in results['tasks'].items():
    print(f'\\n{task.upper()}')
    for name, row in part['variants'].items():
        print(f'{labels[name]:20s} {metrics_line(row)} | обучение {row["fit_seconds"]:.3f} с')
"""
FIG = """
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

colors = ['#A6BCCA', '#2D6078', '#87BDA7', '#126A57']
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.0), layout='constrained')
for ax, task, metric, title in [
    (axes[0], 'classification', 'f1_macro', 'Классификация · macro-F1 ↑'),
    (axes[1], 'regression', 'mae', 'Регрессия · MAE ↓'),
]:
    variants = results['tasks'][task]['variants']
    values = [row['metrics'].get(metric, row['metrics'].get('macro_f1')) for row in variants.values()]
    bars = ax.barh(list(labels.values()), values, color=colors)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt='%.3f', padding=4, fontsize=9)
    ax.margins(x=0.19)
    ax.set_title(title, loc='left', weight='bold')
    ax.grid(axis='x', alpha=.2)
    ax.spines[['top', 'right', 'left']].set_visible(False)
plt.show()
"""
DIAG = """
cl = results['tasks']['classification']['variants']['original_tuned']
rg = results['tasks']['regression']['variants']['original_tuned']
from sklearn.metrics import ConfusionMatrixDisplay
import numpy as np
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.75), layout='constrained')
ConfusionMatrixDisplay.from_predictions(cl['y_true'], cl['y_pred'],
    ax=axes[0], colorbar=False, cmap='GnBu')
axes[0].set(title='NumPy · матрица ошибок', xlabel='Предсказание', ylabel='Фактический класс')
actual, predicted = np.asarray(rg['y_true']), np.asarray(rg['y_pred'])
lo, hi = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
axes[1].plot([lo, hi], [lo, hi], '--', color='#617B84', lw=1)
axes[1].scatter(actual, predicted, color='#126A57', alpha=.55, s=22)
axes[1].set(title='NumPy · прогноз зарплаты', xlabel='Факт, тыс. $', ylabel='Прогноз, тыс. $')
axes[1].grid(alpha=.2)
plt.show()
"""
RESULTS = """
for task, metrics, sign in [('classification', ('f1_macro', 'macro_f1'), 1), ('regression', ('mae',), -1)]:
    variants = results['tasks'][task]['variants']
    key = next(k for k in metrics if k in variants['original_tuned']['metrics'])
    as_score = lambda item: item[1]['metrics'][key]
    winner, row = max(variants.items(), key=lambda item: sign * as_score(item))
    print(f'{task}: {labels[winner]} ({key} = {as_score((winner, row)):.4f})')
    old, new = (variants[n]['metrics'][key] for n in ('original_default', 'original_tuned'))
    print(f'  NumPy до/после подбора: {old:.4f} → {new:.4f}')
"""
def md(text):
    return "markdown", text.strip() + "\n"

def code(text):
    return "code", text.strip() + "\n"

def lab_cells(idx, key, title, purpose, method, module):
    return [
        md(f"# ЛР {idx:02d} · {title}\n\n**Цель:** {purpose}\n\n**Данные:** Tic-Tac-Toe Endgame (UCI №101) и Hitters (ISLR2). [Формулировка и границы работы](УСЛОВИЕ.md)."),
        md("## 01 · Подготовка\nИмпортируем эксперимент и задаём имя алгоритма. Путь находится и из папки ноутбука, и из корня проекта."),
        code(BOOT + f"\nfrom src.experiment import run_lab, save_results\nLAB = {key!r}\n" + LABELS),
        md(f"## 02 · Как работает собственная модель\n{method}\n\nКод написан на NumPy: [реализация](../../src/{module}). Библиотечные модели нужны только для сравнения и метрик."),
        md("## 03 · Эксперимент\nНа одинаковом holdout сравниваем четыре варианта: sklearn и NumPy до и после подбора. Гипотезы проверяем только на обучающих фолдах; тест не участвует в выборе параметров."),
        code(f"results = run_lab(LAB)\nsave_results(results, ROOT / 'outputs' / 'lab_{idx:02d}.json')\n" + TABLE),
        md("## 04 · Проверка гипотез\nСмотрим оценки на обучающих фолдах. Эти числа нельзя сравнивать напрямую с оценками на тесте."),
        code("from pprint import pprint\nfor task, part in results['tasks'].items():\n    print(task)\n    pprint(part['hypothesis'], width=96, sort_dicts=False)"),
        md("## 05 · Сравнение на тесте\nДля классификации выше лучше, для регрессии ниже лучше. Рядом показаны результаты одной и той же отложенной выборки."),
        code(FIG),
        md("## 06 · Диагностика ошибок\nМатрица ошибок показывает, какой класс путается чаще. На графике зарплаты пунктир показывает идеальный прогноз."),
        code(DIAG),
        md("## 07 · Вывод\nСопоставляем лучшую конфигурацию и изменение собственной реализации. Это вывод для данного разбиения, не доказательство превосходства на любых данных."),
        code(RESULTS),
    ]

def conclusions():
    return [
        md("# Сводка · пять алгоритмов\n\nСравниваем собственные и библиотечные модели на двух наборах. Шкалы разных задач не смешиваем. Сначала выполни ЛР 1–5."),
        md("## 01 · Собираем протоколы\nЧитаем только реальные результаты из пяти JSON. Если какого-то файла нет, выводы не достраиваются предположениями."),
        code(BOOT + "\nimport json\nfrom matplotlib import pyplot as plt\n" + LABELS +
        "\nrecords = [json.loads((ROOT / 'outputs' / f'lab_{i:02d}.json').read_text(encoding='utf-8')) for i in range(1, 6)]\n" +
        "titles = ['KNN', 'Линейные', 'CART', 'Лес', 'Бустинг']\nprint('Прочитано протоколов:', len(records))"),
        md("## 02 · Пять алгоритмов на двух задачах\nСравниваем macro-F1 и MAE отдельно. Отмечаем четыре варианта каждой модели, не только победителя."),
        code("""
import numpy as np
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), layout='constrained')
x = np.arange(len(titles))
colors = ['#A6BCCA', '#2D6078', '#87BDA7', '#126A57']
for ax, task, keys, heading in [
    (axes[0], 'classification', ('f1_macro', 'macro_f1'), 'Macro-F1 ↑'),
    (axes[1], 'regression', ('mae',), 'MAE, тыс. $ ↓'),
]:
    for j, (variant, label) in enumerate(labels.items()):
        rows = [r['tasks'][task]['variants'][variant]['metrics'] for r in records]
        key = next(k for k in keys if k in rows[0])
        ax.bar(x + (j - 1.5)*.19, [d[key] for d in rows], width=.18, label=label, color=colors[j])
    ax.set_xticks(x, titles, rotation=15)
    ax.set_title(heading, loc='left', weight='bold')
    ax.grid(axis='y', alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
axes[1].legend(fontsize=8, frameon=False)
plt.show()
"""),
        md("## 03 · Итоги и ограничения\nВыбираем лучшую по метрике конфигурацию среди уже проверенных. Не подбираем после этого новые параметры по тестовому набору."),
        code("""
for task, keys, maximize in [('classification', ('f1_macro', 'macro_f1'), True),
                             ('regression', ('mae',), False)]:
    rows = [(name, variant, v['metrics']) for name, record in zip(titles, records)
            for variant, v in record['tasks'][task]['variants'].items()]
    metric = next(k for k in keys if k in rows[0][2])
    ordered = sorted(rows, key=lambda row: row[2][metric], reverse=maximize)
    for title, variant, values in ordered[:3]:
        print(f'{task:15s} | {title:9s} | {labels[variant]:20s} | {metric}={values[metric]:.4f}')
"""),
        md("**Что нельзя заключить.** Это один общий holdout на задачу. Метрики Tic-Tac-Toe не измеряют умение играть: входом уже служит конечная доска. Hitters описывает исторический сезон; игроки без опубликованной зарплаты исключены, поэтому выводы не переносятся на современный рынок без новой проверки."),
    ]

def build(path, cells, execute=False):
    out = []
    if execute:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    env = {"__name__": "__main__"}
    count = 0
    old = Path.cwd()
    try:
        os.chdir(path.parent)
        for i, (kind, source) in enumerate(cells):
            cell = {"id": f"cell-{i+1:02d}", "cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
            if kind == "code":
                count += 1
                cell.update(execution_count=count if execute else None, outputs=[])
                if execute:
                    with redirect_stdout(io.StringIO()) as buf:
                        exec(compile(source, str(path), "exec"), env)
                    if buf.getvalue():
                        cell["outputs"].append({"output_type":"stream","name":"stdout","text":buf.getvalue().splitlines(keepends=True)})
                    for n in plt.get_fignums():
                        png = io.BytesIO()
                        plt.figure(n).savefig(png, dpi=105, bbox_inches="tight", facecolor="white")
                        cell["outputs"].append({"output_type":"display_data","data":{"image/png":base64.b64encode(png.getvalue()).decode()},"metadata":{}})
                        plt.close(n)
            out.append(cell)
    finally:
        os.chdir(old)
    doc = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","file_extension":".py"}},"cells":out}
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--lab", type=int, choices=range(1,7))
    args = parser.parse_args()
    for i, t in enumerate(LABS, 1):
        if args.lab not in (None, i):
            continue
        p = ROOT / "labs" / f"{i:02d}" / f"lab_{i:02d}.ipynb"
        build(p, lab_cells(i, *t), args.execute)
        _, title, purpose, method, module = t
        (p.parent / "УСЛОВИЕ.md").write_text(
            f"# ЛР {i:02d} · {title}\n\n{purpose}\n\n"
            "На одних и тех же данных сравнить sklearn и собственную реализацию NumPy, "
            "до и после подбора на обучающих фолдах. Зафиксировать результаты и выводы по обеим задачам.\n\n"
            f"**Модель:** {method}\n\n[Ноутбук]({p.name}) · [Код](../../src/{module})\n\n"
            "Это рабочая формулировка по подтверждённой теме, не дословная карточка преподавателя.\n",encoding="utf-8")
        print(p.relative_to(ROOT), flush=True)
    if args.lab in (None, 6):
        build(ROOT / "conclusions" / "conclusions.ipynb", conclusions(), args.execute)

if __name__ == "__main__":
    main()
