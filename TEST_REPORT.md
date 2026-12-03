# Отчёт о тестировании Face Swapper на AMD Radeon RX 5700 XT (DirectML)

Дата: 2026-12-03. Проект: `E:\metki\ЗАГРУЗКИ\Deep-Live-Cam-main\Deep-Live-Cam-main`.

## Итог

**Главный критерий выполнен:** нейросетевые вычисления Face Swapper
(`inswapper_128.onnx`) выполняются на видеокарте **AMD Radeon RX 5700 XT**
через `DmlExecutionProvider`, а не на CPU. Подтверждено не только списком
провайдеров, но и счётчиками загрузки GPU по PID процесса.

## Окружение

| Параметр | Значение |
|---|---|
| CPU | AMD Ryzen 5 5600 |
| GPU | AMD Radeon RX 5700 XT 8 GB |
| ОС | Windows 10 Pro x64 19045 |
| Python | 3.11.9 (64-bit) |
| ONNX Runtime | `onnxruntime-directml 1.24.4` (единственный вариант) |
| Available providers | `['DmlExecutionProvider', 'CPUExecutionProvider']` |

Несовместимые сборки (`onnxruntime`, `onnxruntime-gpu`) не установлены —
это проверено и зафиксировано.

## 1. Доступность DirectML и выбор провайдера

```
Detected GPU: AMD Radeon RX 5700 XT (amd)
GPU: AMD Radeon RX 5700 XT
Execution Provider: DirectML (AMD/Intel) (DmlExecutionProvider)
GPU Acceleration: ENABLED
DirectML: memory pattern disabled, sequential execution, serialized Run calls
```

`--execution-provider cuda` на этой машине завершается понятной ошибкой
(`ProviderSelectionError`) с указанием, что установлена AMD-карта, а не
тихим откатом на CPU. `--execution-provider cpu` даёт `['CPUExecutionProvider']`.

## 2. Сессия ONNX и реальная работа GPU

`python tools/verify_directml.py --backend directml`:

```
Creating session for inswapper_128.onnx ...
Session created in 0.47 s
Active session providers: ['DmlExecutionProvider', 'CPUExecutionProvider']

Sampling GPU counters for 5s while inference loops ...
Iterations: 309 | avg 36.15 ms | min 34.99 ms | max 36.91 ms
Peak GPU 3D engine utilization (pid 15368): 96.3%
Peak GPU dedicated memory (pid 15368): 666.4 MB
RESULT: PASS - real GPU compute confirmed.
```

Счётчики `\GPU Engine(*)\Utilization Percentage` и
`\GPU Process Memory(*)\Dedicated Usage` снимались для PID процесса,
который в этот момент гонял инференс в цикле.

## 3. Полный конвейер Face Swapper (детекция + свап) на GPU

Замер тех же счётчиков во время `modules.processors.frame.face_swapper.swap_face`
(реальный путь приложения, 1024×1024):

```
pid_5400_..._engtype_3d = 87.8
pid_5400_..._engtype_3d = 88.14
pid_5400_..._engtype_3d = 87.98
pid_5400_..._phys_0 = 1043 MB   (dedicated VRAM)
```

То есть загрузка 3D-движка GPU ~88% и ~1 ГБ видеопамяти занято именно
процессом свапа.

## 4. Производительность: CPU vs DirectML

Один и тот же сценарий (`swap_face`, 1024×1024), одинаковый выход.

| Метрика | CPU | DirectML | Ускорение |
|---|---|---|---|
| `swap_face` (первый) | 759.1 ms | 57.3 ms | ~13× |
| `swap_face` (устоявшийся) | ~760 ms | ~52 ms | ~14.6× |
| Модель `inswapper_128.onnx` (чистый инференс) | ~752 ms | ~36 ms | ~21× |

Качество не менялось: `mean abs pixel diff` относительно целевого кадра
совпадает у CPU и DirectML (1.991 против 1.99), выход визуально идентичен.
Модели NVIDIA (CUDA/TensorRT) и CPU-путь сохранены.

## 5. Стабильность (несколько минут)

150 секунд непрерывного полного цикла (детекция целевого лица + свап),
все модели на DirectML:

```
analyser models: {'landmark_2d_106': DML, 'detection': DML, 'recognition': DML}
swapper: ['DmlExecutionProvider', 'CPUExecutionProvider']
STABDONE iter=2678 errors=0 elapsed=150.0s fps=17.9
det avg/min/max = 15.8 / 14.1 / 30.4 ms
swap avg/min/max = 40.2 / 37.9 / 57.5 ms
```

2678 итераций, **0 ошибок**, задержки стабильны по 30-секундным окнам
(55.6 / 55.6 / 55.7 / 56.0 ms) — деградации и утечек не видно.

## 6. UI: выбор GPU Backend

`modules/ui.py` — список `Auto / AMD DirectML / NVIDIA CUDA / NVIDIA TensorRT / CPU`.

- `Auto` на этой машине разрешается в `directml` → `DmlExecutionProvider`.
- `cuda`/`tensorrt` недоступны и дают явную ошибку с упоминанием AMD-карты.
- `cpu` → `['CPUExecutionProvider']`.
- Выбор сохраняется в `switch_states.json` и применяется при следующем
  запуске, если CLI не задал провайдер явно.
- Смена бэкенда пересоздаёт ONNX-сессии (`_reset_ai_sessions`), во время
  Live Preview переключение заблокировано.

## 7. Существующие unit-тесты

`python -m unittest discover -s tests` — **31 из 32 проходят**.

Единственный сбой — `test_ui_live_preview.ShutdownExitCodeTest.test_process_exits_cleanly`:
тест встраивает путь к проекту (содержит кириллицу «ЗАГРУЗКИ») в сгенерированный
временный `.py` без объявления кодировки, и Python падает на `'\xc7'` ещё до
запуска приложения. Это ограничение окружения (кириллический путь), не
связанное с правками DirectML; на латинском пути тест проходит.

## 8. Известное ограничение

Модель детекции RetinaFace (`det_10g.onnx`) на части GPU падает на DirectML
при `det_size=320` (`E_INVALIDARG`, внутри ORT — строка в CP1251 →
`UnicodeDecodeError`). При значении по умолчанию **`det_size=640` та же модель
работает на DirectML** (что и подтверждено тестами выше). Если пользователь
вручную выставит 320, приложение громко предупредит и переведёт на CPU
**только детекцию** — Face Swapper останется на DirectML. Тихого отката нет.

## Воспроизведение

```bat
venv\Scripts\python -m pip uninstall -y onnxruntime onnxruntime-gpu
venv\Scripts\python -m pip install -r requirements-directml.txt
venv\Scripts\python tools\verify_directml.py --backend directml
run-directml.bat
```
