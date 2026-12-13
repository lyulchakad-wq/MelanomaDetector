# Установка и настройка Python

Для проекта создаётся отдельное окружение. Выберите один из способов: **venv + pip** или **conda**. Для первого способа достаточно Python.

| Файл | Инструмент | Содержимое |
|------|------------|------------|
| `requirements.txt` | `pip` | Пакеты Python и ограничения версий |
| `environment.yml` | `conda` | Python 3.11 и пакеты из `requirements.txt` |
| `.python-version` | `pyenv` (по желанию) | Версия Python 3.11 |

## Версия Python

**Рекомендуется Python 3.11.** Также подойдут Python 3.10 и 3.12. Для закреплённой в проекте версии TensorFlow нет сборок для Python 3.13 и новее. Ошибка `No matching distribution found for tensorflow` возможна при попытке установить зависимости на более новой версии Python. Несколько версий Python могут быть установлены одновременно.

Проверьте доступные версии:

```bash
# Windows PowerShell или cmd
py --list

# macOS / Linux
python3 --version
python3.11 --version
```

## Способ А. venv и pip

### Шаг 1. Установите Python 3.11

Если Python 3.11 уже установлен, перейдите к шагу 2.

**Windows**

1. На [сайте Python](https://www.python.org/downloads/windows/) скачайте 64-разрядный установщик Python 3.11.x.
2. В установщике отметьте **Add python.exe to PATH** и **Use admin privileges when installing py.exe**. Нажмите **Install Now**.
3. В конце установки нажмите **Disable path length limit**, если появится такая кнопка. Это позволит создавать длинные пути, которые встречаются в TensorFlow.
4. Откройте новое окно PowerShell и выполните `py -3.11 --version`.

Для установки из PowerShell можно выполнить `winget install Python.Python.3.11`.

**macOS**

```bash
brew install python@3.11        # установка через Homebrew
```

Установщик также доступен на [сайте Python](https://www.python.org/downloads/macos/).

**Linux (Ubuntu/Debian)**

```bash
sudo apt update
sudo apt install python3.11 python3.11-venv
# Если Python 3.11 отсутствует в репозитории Ubuntu:
# sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt update
```

### Шаг 2. Откройте терминал в корне проекта

```bash
cd path/to/melanoma-detector
```

Подставьте путь к своей папке. В Windows можно открыть её в Проводнике, нажать правой кнопкой мыши и выбрать **Открыть в терминале**.

### Шаг 3. Создайте виртуальное окружение

Команда создаст папку `.venv` с копией интерпретатора Python 3.11.

```bash
# Windows
py -3.11 -m venv .venv

# macOS / Linux
python3.11 -m venv .venv
```

### Шаг 4. Активируйте окружение

| Система или оболочка | Команда |
|----------------------|---------|
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows cmd | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

После активации в начале приглашения появится `(.venv)`. Команды `python` и `pip` будут использовать это окружение.

Если PowerShell сообщает, что выполнение сценариев отключено, выполните команду ниже, подтвердите изменение кнопкой `Y` и повторите активацию:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Проверьте версию:

```bash
python --version      # ожидается Python 3.11.x
```

### Шаг 5. Установите зависимости

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Установка занимает несколько минут. Основную часть загрузки объёмом около 1–2 ГБ составляет TensorFlow.

### Шаг 6. Проверьте установку

Выполните команды из раздела [Проверка окружения](#проверка-окружения).

## Способ Б. conda, Anaconda или Miniconda

Этот вариант подойдёт, если вы уже используете Anaconda или не можете установить Python 3.11 напрямую.

1. Если conda ещё нет, установите [Miniconda](https://docs.conda.io/en/latest/miniconda.html).
2. Откройте **Anaconda Prompt** в Windows или терминал в macOS/Linux. Перейдите в корень проекта:
   ```bash
   cd path/to/melanoma-detector
   ```
3. Создайте окружение. Команда установит Python 3.11 и пакеты из `requirements.txt`:
   ```bash
   conda env create -f environment.yml
   ```
4. Активируйте окружение:
   ```bash
   conda activate melanoma-detector
   ```
5. Перейдите к разделу [Проверка окружения](#проверка-окружения).

Команды для работы с окружением:

```bash
conda env update -f environment.yml --prune   # обновить после изменения requirements.txt
conda deactivate                             # выйти из окружения
conda env remove -n melanoma-detector        # удалить окружение
```

## Проверка окружения

Выполните команды при активном окружении:

```bash
# 1. Версия Python должна быть в диапазоне 3.10–3.12.
python --version

# 2. Проверьте импорт основных библиотек.
python -c "import tensorflow as tf, keras, gradio, huggingface_hub, kagglehub; print('TensorFlow', tf.__version__, '| Keras', keras.__version__, '| Gradio', gradio.__version__)"

# 3. Запустите модульные тесты. Скачивать модель и данные не требуется.
pytest -q

# 4. Проверьте загрузку модели. При первом запуске скачивается файл объёмом около 10 МБ.
python -c "from src.model import load_model; print(load_model().input_shape)"
```

Если проверки прошли, запустите приложение:

```bash
python app.py
```

Откройте [http://127.0.0.1:7860](http://127.0.0.1:7860) в браузере.

## Повторный запуск

Окружение создаётся один раз. В новом терминале перейдите в папку проекта и активируйте его подходящей командой.

```bash
cd path/to/melanoma-detector
.venv\Scripts\Activate.ps1      # Windows PowerShell
source .venv/bin/activate       # macOS / Linux
conda activate melanoma-detector  # conda
python app.py
```

Для выхода из окружения используйте `deactivate` в venv или `conda deactivate` в conda.

Если установка повреждена, выйдите из окружения, удалите папку `.venv` и повторите шаги 3–5.

```bash
deactivate
# Windows cmd: rmdir /s /q .venv
# Windows PowerShell: Remove-Item -Recurse -Force .venv
# macOS / Linux: rm -rf .venv
```

Чтобы другой человек мог воспроизвести ваше окружение, сохраните точные версии пакетов:

```bash
pip freeze > requirements-lock.txt
# Установка из этого списка: pip install -r requirements-lock.txt
```

## VS Code и PyCharm

- **VS Code.** Нажмите `Ctrl+Shift+P`, выберите **Python: Select Interpreter** и укажите `.venv` или окружение conda `melanoma-detector`. Новые терминалы VS Code будут активировать выбранное окружение.
- **PyCharm.** Откройте **Settings → Project → Python Interpreter → Add Interpreter → Existing** и выберите `.venv\Scripts\python.exe` под Windows или `.venv/bin/python` под macOS/Linux.

## Устранение неполадок

| Проблема | Решение |
|----------|---------|
| `No matching distribution found for tensorflow` | Проверьте версию и разрядность интерпретатора. Создайте окружение заново на 64-разрядном Python 3.11 |
| Команда `py` не найдена в Windows | Переустановите Python с отмеченным пунктом `py launcher` или используйте полный путь, например `C:\Users\<имя>\AppData\Local\Programs\Python\Python311\python.exe -m venv .venv` |
| Команда `python` открывает Microsoft Store | В Windows перейдите в **Параметры → Приложения → Дополнительные параметры приложений → Псевдонимы выполнения приложений** и отключите псевдонимы `python.exe` и `python3.exe` |
| `OSError: [Errno 2] No such file or directory` при очень длинном пути | Включите поддержку длинных путей в Windows. Повторно запустите установщик Python и выберите **Modify → Disable path length limit** либо задайте `HKLM\SYSTEM\CurrentControlSet\Control\FileSystem\LongPathsEnabled = 1` в реестре. Затем повторите установку |
| `ImportError: DLL load failed` при импорте TensorFlow в Windows | Установите [Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe) |
| `ModuleNotFoundError` после установки пакетов | Активируйте окружение. Проверьте, что приглашение начинается с `(.venv)` и `python --version` показывает нужную версию |
| `ModuleNotFoundError: No module named 'src'` | Выполняйте команды из корневой папки проекта |
| `externally-managed-environment` в Linux/macOS | Активируйте `.venv` перед установкой зависимостей |
| `ValueError` при загрузке файла `.keras` | Если установлена Keras 2, выполните `pip install -U "keras>=3" "tensorflow>=2.16,<2.20"` |
| Медленный первый запуск | Приложение скачивает модель и импортирует TensorFlow. Повторные запуски обычно быстрее |

Закреплённые в проекте версии TensorFlow работают на обычном процессоре в Windows без WSL. Для классификации одного снимка этого достаточно.
