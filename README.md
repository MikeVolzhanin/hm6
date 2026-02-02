# HH Salary Regressor

CLI-приложение для обучения и инференса регрессионной модели зарплаты (рубли) на основе признаков,
полученных из вашего пайплайна (выход: `x_data.npy`, `y_data.npy`).

## Требуемый интерфейс (по ТЗ)

### Инференс
```bash
python app path/to/x_data.npy
```

Поведение:
- печатает в stdout Python-список `list[float]` с предсказанными зарплатами (рубли)
- **сохраняет предсказания в JSON** (по умолчанию `predictions.json` в текущей директории)

Можно указать путь для JSON:
```bash
python app path/to/x_data.npy --output out/predictions.json
```

### Обучение
```bash
python train.py --x path/to/x_train.npy --y path/to/y_train.npy
```

После обучения веса сохраняются в:
- `resources/salary_model.joblib`

## Формат данных

- `x_data.npy`: 2D массив `shape = (n_samples, n_features)`
- `y_data.npy`: 1D массив `shape = (n_samples,)`, значения — зарплата в рублях (float)

> Если в `x_data.npy` есть NaN — это поддерживается: в модели используется `SimpleImputer`.
> Если NaN есть в `y_data.npy` — обучение будет остановлено (таргет нужно очистить заранее).

## Установка и запуск (Linux/macOS)

### Виртуальное окружение
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### Зависимости
```bash
pip install -r requirements.txt
```

## Пример полного цикла

```bash
# 1) train
python train.py --x data/x_train.npy --y data/y_train.npy --verbose

# 2) predict
python app data/x_data.npy --output predictions.json --verbose
```

В результате:
- `resources/salary_model.joblib` — веса модели
- `predictions.json` — предсказания

## Формат `predictions.json`

```json
{
  "predictions_rub": [42000.0, 61500.5, 0.0]
}
```

## Структура репозитория
- `app` / `app.py` — CLI инференса (по ТЗ используется `python app ...`)
- `train.py` — обучение
- `src/` — библиотечный код (валидация, моделирование, JSON)
- `resources/` — артефакты модели (веса)

## Траблшутинг

**Ошибка: `Model file not found ...`**
- Сначала запусти обучение:
  ```bash
  python train.py --x ... --y ...
  ```

**Ошибка про NaN в `y`**
- Таргет нельзя импутировать “вслепую”. Нужно удалить строки с неизвестной зарплатой и синхронно удалить их из X.

## Code style
В проекте есть `pyproject.toml` с настройками для Black/Ruff/Mypy.
Если хочешь прогнать линтеры локально:
```bash
pip install ruff black mypy
ruff check .
black .
mypy .
```
