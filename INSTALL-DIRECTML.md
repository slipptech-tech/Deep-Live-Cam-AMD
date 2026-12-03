# Установка Deep Live Cam с ускорением AMD через DirectML

Инструкция для Windows. Проверено на Python 3.11.9 + AMD Radeon RX 5700 XT.

## Требования

- Windows 10 (версия 1903 или новее) / Windows 11, 64-bit.
- GPU с поддержкой DirectX 12 (любая AMD Radeon, Intel Arc/Iris, а также NVIDIA как запасной путь).
- Python 3.11 (64-bit). Скачать: https://www.python.org/downloads/windows/
- Драйвер AMD Adrenalin актуальной версии.

## 1. Виртуальное окружение

```bat
cd /d "E:\metki\ЗАГРУЗКИ\Deep-Live-Cam-main\Deep-Live-Cam-main"
python -m venv venv
venv\Scripts\python -m pip install --upgrade pip
```

## 2. Удалить несовместимые варианты ONNX Runtime

`onnxruntime`, `onnxruntime-gpu`, `onnxruntime-directml` — это разные сборки
**одного и того же** пакета `onnxruntime`. Ставить их одновременно нельзя:
файлы перетирают друг друга, и провайдер может «тихо» оказаться CPU.

```bat
venv\Scripts\python -m pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-directml
```

## 3. Установить зависимости с DirectML

```bat
venv\Scripts\python -m pip install -r requirements-directml.txt
```

Ставится `onnxruntime-directml==1.24.4` — единственный GPU-вариант,
который нужен для AMD. Базовые зависимости (numpy, insightface, opencv,
PySide6 и т.д.) подтягиваются из `requirements.txt` автоматически.

Модели `insightface` (`buffalo_l`) и `inswapper_128.onnx` скачиваются при
первом запуске. Если их нет в `models\inswapper_128.onnx`, положите файл
туда вручную.

## 4. Запуск

```bat
run-directml.bat
```

Скрипт сам подхватит `venv`, если он есть, и передаст
`--execution-provider directml`. При старте в консоли должно появиться:

```
GPU: AMD Radeon RX 5700 XT
Execution Provider: DirectML (AMD/Intel) (DmlExecutionProvider)
GPU Acceleration: ENABLED
```

Если вместо этого написано `GPU Acceleration: DISABLED` — DirectML не
подхватился, см. раздел «Проблемы».

## 5. Проверка реального использования GPU

```bat
venv\Scripts\python tools\verify_directml.py --backend directml
```

Инструмент не просто смотрит список провайдеров — он запускает модель
`inswapper_128.onnx` в цикле и на Windows снимает счётчики
`GPU Engine` / `GPU Process Memory` по PID процесса. Успех выглядит так:

```
Active session providers: ['DmlExecutionProvider', 'CPUExecutionProvider']
Iterations: 309 | avg 36.15 ms | min 34.99 ms | max 36.91 ms
Peak GPU 3D engine utilization (pid 15368): 96.3%
Peak GPU dedicated memory (pid 15368): 666.4 MB
RESULT: PASS - real GPU compute confirmed.
```

Код возврата `0` — вычисления реально идут на GPU.

## Выбор бэкенда в интерфейсе

В настройках появился список **GPU Backend**:
`Auto / AMD DirectML / NVIDIA CUDA / NVIDIA TensorRT / CPU`.

- `Auto` на AMD выбирает DirectML, на NVIDIA — CUDA, иначе CPU.
- Выбор сохраняется в `switch_states.json` и применяется при следующем
  запуске (если в командной строке не был явно указан провайдер).
- Смена бэкенда пересоздаёт ONNX-сессии. Во время Live Preview менять
  нельзя — сначала остановите превью.

## Переключение на NVIDIA CUDA

```bat
venv\Scripts\python -m pip uninstall -y onnxruntime-directml
venv\Scripts\python -m pip install -r requirements-cuda.txt
run-cuda.bat
```

Нужны CUDA-совместимый драйвер NVIDIA и CUDA/cuDNN под версию
`onnxruntime-gpu`.

## Проблемы

**`GPU Acceleration: DISABLED` / «DirectML unavailable».**
Проверьте, что установлен ровно `onnxruntime-directml` и нет остатков
`onnxruntime-gpu`:
```bat
venv\Scripts\python -c "import onnxruntime, importlib.metadata as m; print(m.version('onnxruntime-directml') if True else ''); print(onnxruntime.get_available_providers())"
```
В списке должен быть `DmlExecutionProvider`.

**«DirectML could not run the 'detection' model ... runs on CPU».**
У RetinaFace (`det_10g.onnx`) на некоторых GPU есть баг при `det_size=320`.
При значении по умолчанию `640` модель работает на DML. Сообщение означает,
что упала только детекция лиц; **сам свап остаётся на DirectML**. Верните
`det_size = 640` (по умолчанию), чтобы детекция шла на GPU.

**Свап медленный, как на CPU.**
Запустите `tools\verify_directml.py`. Если он показывает PASS, а приложение
медленное — проверьте, что в консоли `Execution Provider: DirectML`.
Если в UI выбран `CPU`, переключите на `Auto` или `AMD DirectML`.
