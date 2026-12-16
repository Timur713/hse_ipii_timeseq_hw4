# ДЗ 4. Вероятностный прогноз спроса

В [hw4.ipynb](hw4.ipynb) сравниваю недельный прогноз и MLP на 14 дней.
Все параметры собраны в словаре `config` сразу после импортов.
Код модели и обучения лежит в [model.py](model.py).

## Запуск

В папке с ноутбуком (Python 3.14):

```bash
python -m pip install -r requirements.txt
python -m notebook hw4.ipynb
```

Запустите все ячейки по порядку. Ноутбук сам скачает
[Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)
(Daqing Chen, UCI, CC BY 4.0) и сохранит прогнозы в `forecasts.csv.gz`.
