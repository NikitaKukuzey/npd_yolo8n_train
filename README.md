# YOLOv8n: дорожная детекция с раздельными day/night-метриками

Проект обучает YOLOv8 на семи классах NVPDYF BDD100K и применяет
`ZeroDCETransform` только к выбранным группам времени суток. Встроенный
augmentation pipeline Ultralytics не используется: остаются только letterbox и
явно перечисленные в Hydra-конфиге photometric transforms.

Источники:

- датасет: <https://www.kaggle.com/datasets/nikitakukuzey/nvpdyf-bdd100k>;
- Zero-DCE transform: ветка `model-benchmark` репозитория
  <https://github.com/Antonoof/Yandex-night-vision-Detection/tree/model-benchmark>;
- в конфиге зафиксирован commit
  `26b61333c8fe6bdf39aacc41fab29fdc58b09ea3`.

## Что реализовано

- автоматическое скачивание Kaggle Dataset по URL или `owner/slug`;
- чтение `data.yaml` и `timeofday.csv` с проверкой покрытия каждого изображения;
- YOLOv8 detection loss с настраиваемыми `box_gain`, `cls_gain`, `dfl_gain`;
- подключение совместимого custom criterion через `loss._target_` и `loss.kwargs`;
- Adam/AdamW/SGD, `lr`, `weight_decay`, gradient accumulation, AMP и clipping;
- scheduler `cosine`, `linear`, `constant`, `step` или `none`, включая warmup;
- произвольные geometry-preserving transforms через `_target_`;
- для каждой transform — независимые `apply_to: [day]`, `[night]` или `[all]`
  и `splits: [train, val, test]`;
- online/offline Comet-логирование;
- `best.pt`, `last.pt`, resolved config и итоговый YAML с метриками;
- resume из `last.pt`.

Для `all`, `day` и `night` отдельно считаются:

- loss и компоненты `box_loss`, `cls_loss`, `dfl_loss`;
- `mAP` (= `mAP50-95`), `mAP50`, `mAP70`;
- `mAR@100`;
- `mAP_small`, `mAP_medium`, `mAP_large`;
- `mAP50_per_class/<class>` для каждого из семи классов.

Дополнительно логируется абсолютный разрыв day/night по основным метрикам.
`grad_norm`, LR каждой optimizer group и online train loss пишутся в процессе
обучения. По умолчанию `val` оценивается каждую эпоху, а `train`, `val`, `test`
— один раз по лучшему checkpoint после обучения. Поэтому test split не участвует
в выборе модели. Это можно изменить через `evaluation.during_training_splits`.

## Установка

Рекомендуется Python 3.10–3.12 и отдельное окружение:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Если нужна конкретная CUDA-сборка PyTorch, сначала установите совместимые
`torch` и `torchvision` по инструкции PyTorch, затем остальные зависимости.

Для Kaggle настройте `~/.kaggle/kaggle.json` или переменные окружения,
поддерживаемые Kaggle CLI (`KAGGLE_USERNAME`/`KAGGLE_KEY` либо API token).
Секреты не записываются в Hydra-конфиг.

Для Comet online:

```bash
export COMET_API_KEY='...'
```

## Запуск

```bash
python train_yolov8.py
```

Первый запуск скачает датасет в `data/nvpdyf-bdd100k`, клонирует transform
repository в `.cache/Yandex-night-vision-Detection` и загрузит `yolov8n.pt`,
если весов ещё нет локально.

Полезные Hydra overrides:

```bash
# Быстрый smoke run без внешнего логирования
python train_yolov8.py comet.mode=disabled training.num_epochs=1 \
  evaluation.final_splits='[val]'

# Другие batch size, LR, weight decay и scheduler
python train_yolov8.py training.batch_size=32 optimizer.lr=0.0005 \
  optimizer.weight_decay=0.001 scheduler.name=linear

# Применять Zero-DCE только к дневным изображениям
python train_yolov8.py 'transforms.pipeline.0.apply_to=[day]'

# Применять его к обеим группам, но только при обучении
python train_yolov8.py 'transforms.pipeline.0.apply_to=[day,night]' \
  'transforms.pipeline.0.splits=[train]'

# Offline Comet archive
python train_yolov8.py comet.mode=offline

# Resume
python train_yolov8.py training.resume_from=/absolute/path/to/last.pt
```

Чтобы отключить Zero-DCE:

```bash
python train_yolov8.py transforms.pipeline.0.enabled=false
```

Чтобы добавить ещё одну photometric transform, добавьте элемент в
`transforms.pipeline`:

```yaml
- name: my_transform
  enabled: true
  _target_: my_package.MyTransform
  apply_to: [day]
  splits: [train]
  probability: 0.5
  input_format: pil       # pil | numpy | tensor
  call_style: positional  # positional | albumentations
  kwargs:
    strength: 0.2
```

Transform должна сохранять высоту и ширину изображения. Геометрические
аугментации намеренно запрещены, потому что этот pipeline не меняет bounding
boxes. Для Albumentations ожидается результат вида `{"image": ...}`.

## Формат датасета

Ожидается стандартная структура YOLO:

```text
dataset-root/
├── data.yaml
├── timeofday.csv
├── images/{train,val,test}/*
└── labels/{train,val,test}/*.txt
```

Пример CSV:

```csv
image,timeofday
train/0000f77c-6257be58.jpg,daytime
```

Поддерживаются `day`, `daytime`, `night`, `nighttime`. Сопоставление сначала
идёт по относительному пути, затем по basename только если он однозначен.

Порядок классов проверяется по `data.yaml`; для указанного датасета:

| ID | class |
|---:|---|
| 0 | bicycle |
| 1 | bus |
| 2 | car |
| 3 | motorcycle |
| 4 | person |
| 5 | traffic light |
| 6 | truck |

## Важные детали оценки

- COCO-style mAP считается через TorchMetrics с IoU `0.50:0.05:0.95` и
  максимумом 100 detections на изображение.
- YOLO loss-компоненты нормируются на число изображений, чтобы значения для
  mixed, day-only и night-only batch можно было сравнивать напрямую.
- `mAP70` и per-class `mAP50` извлекаются из полной precision tensor, а не
  аппроксимируются.
- Small/medium/large считаются после обратного преобразования boxes в исходное
  разрешение изображения.
- Если в day/night subgroup нет ground-truth экземпляров конкретного класса,
  для его `mAP50` логируется `evaluation.missing_class_value` (по умолчанию
  `-1.0`).
- Final evaluation train split может занять заметное время. Уберите `train` из
  `evaluation.final_splits`, если он не нужен.

Если поставить Zero-DCE на CUDA (`kwargs.device=cuda`), необходимо одновременно
задать `training.num_workers=0`: CUDA-модель transform нельзя безопасно
исполнять внутри нескольких DataLoader workers.

В production pipeline применение transform только ночью предполагает наличие
timeofday-признака (или отдельного day/night classifier). В этом скрипте таким
признаком служит `timeofday.csv`.
