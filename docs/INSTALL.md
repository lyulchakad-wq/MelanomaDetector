# Installation guide: Python environment

This guide creates an isolated Python environment for the project and installs
all packages from the project's environment files:

| File | Used by | Content |
|------|---------|---------|
| `requirements.txt` | `pip` (Option A) | list of Python packages and versions |
| `environment.yml` | `conda` (Option B) | Python 3.11 + the packages from `requirements.txt` |
| `.python-version` | `pyenv` (optional) | the Python version, `3.11` |

Pick **one** option. **Option A (venv + pip)** is the simplest and needs only Python.

---

## Which Python version?

**Use Python 3.11.** Python 3.10 and 3.12 also work.

TensorFlow, which runs the model, supports only Python **3.9–3.12**. With
Python 3.13 or newer, `pip install -r requirements.txt` fails with
*"No matching distribution found for tensorflow"*. You do not need to remove
a newer Python: several versions can be installed side by side.

Check which versions you have:

```bash
# Windows (PowerShell or cmd)
py --list

# macOS / Linux
python3 --version
python3.11 --version
```

---

## Option A: venv + pip (recommended)

### Step 1. Install Python 3.11 (skip if you already have it)

**Windows**
1. Download **Python 3.11.x, Windows installer (64-bit)** from
   <https://www.python.org/downloads/windows/>.
2. In the installer, tick **"Add python.exe to PATH"** and
   **"Use admin privileges when installing py.exe"**, then click *Install Now*.
3. At the end, click **"Disable path length limit"** if the button is shown.
   TensorFlow has very long file paths.
4. Open a **new** PowerShell window and check the installation with `py -3.11 --version`.

You can also install it from the terminal:
`winget install Python.Python.3.11`

**macOS**
```bash
brew install python@3.11        # with Homebrew
# or download the macOS installer from https://www.python.org/downloads/macos/
```

**Linux (Ubuntu/Debian)**
```bash
sudo apt update
sudo apt install python3.11 python3.11-venv
# if python3.11 is not found:
#   sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt update
```

### Step 2. Open a terminal in the project folder

```bash
cd path/to/melanoma-detector
```

On Windows you can open the folder in Explorer, then right-click and choose
*Open in Terminal*.

### Step 3. Create the virtual environment

This creates a `.venv` folder inside the project with its own copy of
Python 3.11.

```bash
# Windows
py -3.11 -m venv .venv

# macOS / Linux
python3.11 -m venv .venv
```

### Step 4. Activate the environment

| System / shell | Command |
|----------------|---------|
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows cmd | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

After activation, the prompt starts with `(.venv)`. Every `python` and `pip`
command now uses the environment.

> **PowerShell error *"running scripts is disabled on this system"*?**
> Run this once, answer `Y`, and activate again:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
> ```

Check that the right Python is active:

```bash
python --version      # must show Python 3.11.x
```

### Step 5. Install all packages from `requirements.txt`

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This downloads about 1–2 GB, mostly TensorFlow, and takes a few minutes.

### Step 6. Verify the installation

Continue with [Verify the environment](#verify-the-environment) below.

---

## Option B: conda / Anaconda / Miniconda

Use this option if you already work with Anaconda, or if you cannot install
Python 3.11 directly.

1. Install **Miniconda** if you do not have conda:
   <https://docs.conda.io/en/latest/miniconda.html>.
2. Open **Anaconda Prompt** on Windows, or a terminal on macOS/Linux, and go
   to the project folder:
   ```bash
   cd path/to/melanoma-detector
   ```
3. Create the environment from `environment.yml`. This installs Python 3.11
   and then all packages from `requirements.txt`.
   ```bash
   conda env create -f environment.yml
   ```
4. Activate it:
   ```bash
   conda activate melanoma-detector
   ```
5. Continue with [Verify the environment](#verify-the-environment).

Useful conda commands:

```bash
conda env update -f environment.yml --prune   # after requirements.txt changes
conda deactivate                              # leave the environment
conda env remove -n melanoma-detector         # delete the environment
```

---

## Verify the environment

Run these commands with the environment **activated**:

```bash
# 1. Python version (must be 3.10-3.12)
python --version

# 2. Main libraries import correctly
python -c "import tensorflow as tf, keras, gradio, huggingface_hub, kagglehub; print('TensorFlow', tf.__version__, '| Keras', keras.__version__, '| Gradio', gradio.__version__)"

# 3. Unit tests (no download needed, a few seconds)
pytest -q

# 4. Model download + one prediction (first run downloads the model, ~10 MB)
python -c "from src.model import load_model; m = load_model(); print('Model OK, input', m.input_shape)"
```

If all four commands succeed, start the app:

```bash
python app.py
```

Then open <http://127.0.0.1:7860>.

---

## Daily use

The environment only needs to be created once. Each time you open a new
terminal:

```bash
cd path/to/melanoma-detector
.venv\Scripts\Activate.ps1      # Windows PowerShell  (conda: conda activate melanoma-detector)
source .venv/bin/activate       # macOS / Linux
python app.py
```

Leave the environment with `deactivate` (venv) or `conda deactivate` (conda).

**Recreate from scratch** (for example after a broken install):

```bash
deactivate
# Windows
rmdir /s /q .venv          # cmd   (PowerShell: Remove-Item -Recurse -Force .venv)
# macOS / Linux
rm -rf .venv
```

Then repeat steps 3–5.

**Save exact versions** of a working setup, so your mentor gets the same
environment:

```bash
pip freeze > requirements-lock.txt
# others install with:  pip install -r requirements-lock.txt
```

---

## VS Code / PyCharm

- **VS Code:** press `Ctrl+Shift+P`, choose **Python: Select Interpreter**, then pick
  `.venv` (or `melanoma-detector` for conda). New terminals in VS Code will
  activate it automatically.
- **PyCharm:** go to *Settings → Project → Python Interpreter → Add Interpreter →
  Existing*, then choose `.venv\Scripts\python.exe` (Windows) or
  `.venv/bin/python` (macOS/Linux).

---

## Troubleshooting

| Problem | Cause / fix |
|---------|-------------|
| `No matching distribution found for tensorflow` | Wrong Python version (3.13+ or 32-bit). Recreate the env with Python 3.11 64-bit. |
| `py` is not recognized (Windows) | Python was installed without the launcher. Reinstall and tick *py launcher*, or use the full path, e.g. `C:\Users\<you>\AppData\Local\Programs\Python\Python311\python.exe -m venv .venv`. |
| `python` opens the Microsoft Store (Windows) | *Settings → Apps → Advanced app settings → App execution aliases* → turn off the `python.exe` / `python3.exe` aliases. |
| `OSError: [Errno 2] No such file or directory` with a very long path during install (Windows) | Enable long paths: rerun the Python installer → *Modify* → *Disable path length limit*, or set registry `HKLM\SYSTEM\CurrentControlSet\Control\FileSystem\LongPathsEnabled = 1`, then reinstall. |
| `ImportError: DLL load failed` when importing TensorFlow (Windows) | Install the **Microsoft Visual C++ Redistributable (x64)**: <https://aka.ms/vs/17/release/vc_redist.x64.exe>. |
| `ModuleNotFoundError` although packages are installed | The environment is not active. Check that the prompt shows `(.venv)` and that `python --version` shows 3.11. |
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project root folder, not from inside `src/`. |
| `externally-managed-environment` error (Linux/macOS) | You are using the system Python. Activate `.venv` first. |
| `ValueError` when loading the `.keras` model | Old Keras 2 installed. Run `pip install -U "keras>=3" "tensorflow>=2.16"`. |
| Slow first start | The first run downloads the model and imports TensorFlow. Later starts are faster. |

TensorFlow on native Windows runs on the **CPU only**. That is fine for this
project, because MobileNetV2 predicts one image in well under a second.
