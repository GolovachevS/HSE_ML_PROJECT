# Обнаружение мошеннических финансовых транзакций

## Цель работы

Построить и сравнить несколько семейств моделей для детектирования мошенничества в финансовых транзакциях на сильно несбалансированных данных.  
Задача: бинарная классификация `isFraud` по признакам транзакции.

## Описание проекта

Проект реализует полный ML-процесс для задачи fraud detection:

- Использование реального синтетического датасета PaySim с HuggingFace Datasets
- Сравнение трех семейств моделей: классические алгоритмы (LogReg), ансамбли (RandomForest, HistGradientBoosting), нейросеть (MLP)
- Реализация метрик качества и визуализаций **с нуля** (confusion matrix, precision/recall/F1, ROC/PR-кривые, AUC)
- Интерактивное Streamlit приложение для инференса

## Выполненные дополнительные требования

| Критерий | Детали |
|----------|--------|
| **Streamlit приложение** | [`streamlit/app.py`](streamlit/app.py) — готово к деплою на Hugging Face Spaces |
| **Сравнение семейств моделей** | LogReg, RandomForest, HistGradientBoosting, MLP |
| **Метрики и визуализации с нуля** | Реализация confusion matrix, precision/recall/F1, ROC/PR-кривых, AUC без sklearn |

## Структура проекта

```
HSE_ML_PROJECT/
├── notebooks/
│   └── fraud_detection.ipynb
├── scripts/
│   └── download_dataset.py
├── streamlit/
│   └── app.py
├── setup.sh
└── requirements.txt
```

## Запуск проекта

1. Создайте виртуальное окружение и установите зависимости:
   ```bash
   ./setup.sh
   ```
2. Запустите скрипт для скачивания датасета:
   ```bash
   python scripts/download_dataset.py
   ```
   Результат будет сохранен в `data/raw/transactions.csv`.

## Данные

- **Источник:** [PaySim Synthetic Financial Datasets for Fraud Detection](https://huggingface.co/datasets/purulalwani/Synthetic-Financial-Datasets-For-Fraud-Detection)
- **Размер:** 6.3 млн транзакций, используется случайная подвыборка 500 000 для обучения
- **Ключевые признаки:** step, type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest, engineered features (deltaOrig, deltaDest, amount_to_oldbalanceOrg, amount_to_oldbalanceDest)
- **Целевая переменная:** `isFraud` (0/1)

## Используемые алгоритмы

- **Logistic Regression:** интерпретируемый baseline, устойчив к дисбалансу с class_weight
- **RandomForest:** ансамбль деревьев, хорошо работает с табличными данными
- **HistGradientBoosting:** лучший результат по cost
- **MLP (нейросеть):** сравнение с классическими подходами

**Обоснование:**  
Ансамбли и бустинг — лучший баланс качества и интерпретируемости для табличных данных с дисбалансом. LogReg — baseline, MLP — для сравнения с нейросетями.

## Метрики и оценка качества

### Использованные метрики

- **PR-AUC (Average Precision):** приоритетная метрика из-за сильного дисбаланса классов
- **ROC-AUC:** качество ранжирования
- **Precision, Recall, F1:** для анализа trade-off между FP и FN
- **Cost-based metric:** $Cost = C_{FN} \cdot FN + C_{FP} \cdot FP$, где $C_{FN} = 10$, $C_{FP} = 1$

### Реализация метрик с нуля

В ноутбуке реализованы вручную (без sklearn):

- Confusion matrix (TP, TN, FP, FN)
- Precision, Recall, F1
- ROC-кривая и ROC-AUC (метод трапеций)
- PR-кривая и PR-AUC (метод трапеций)

**Верификация:** результаты совпадают с метриками sklearn (различия < 1e-7).

## Итоговые результаты

| Модель                | Test PR-AUC | Test ROC-AUC | Test Cost | FP | FN | Порог (t*) |
|-----------------------|-------------|--------------|-----------|----|----|------------|
| HistGradientBoosting  | **0.971**   | **0.99996**  | **26**    | 26 | 0  | 0.166      |
| RandomForest          | 0.882       | 0.9787       | 175       | 15 | 16 | 0.112      |
| MLP                   | 0.836       | 0.9987       | 234       | 24 | 21 | 0.710      |
| Logistic Regression   | 0.757       | 0.9985       | 332       | 102| 23 | 0.968      |

**Вывод:**  
Лучший результат по бизнес-метрике cost и PR-AUC показал HistGradientBoosting. Модель не пропускает ни одного fraud на тесте при минимальном числе ложных срабатываний.

## Демонстрация

### Интерактивное приложение

- [`streamlit/app.py`](streamlit/app.py) — Streamlit интерфейс для проверки транзакций
- Вводите параметры транзакции — получаете вероятность fraud и решение по порогу

```bash
source venv/bin/activate
streamlit run streamlit/app.py
```
После этого откройте ссылку из консоли в браузере.

### Jupyter ноутбук

- [`notebooks/fraud_detection.ipynb`](notebooks/fraud_detection.ipynb) — полный пайплайн: EDA, feature engineering, обучение, сравнение моделей, метрики с нуля
```bash
source venv/bin/activate
jupyter notebook notebooks/fraud_detection.ipynb
```
## Презентация

- [Ссылка на презентацию](https://docs.google.com/presentation/d/1BiMCl3YgcHR9Amq0Hzs8DC8Brj9EJZcz/edit?usp=drive_link&ouid=102541230770958537150&rtpof=true&sd=true)

## Авторы

- Артамонова Анна
- Головачев Сергей
