# venv/Include — Python Virtual Environment Header Files

This directory is part of the **Python 3.12 virtual environment** (`venv`) and is managed automatically by Python. It contains C extension header files used when compiling Python packages that have native C/C++ extensions.

---

## 📋 Purpose
The `Include/` folder provides the **Python C API header files** (`Python.h`, etc.) required for compiling packages that have native C/C++ bindings (such as `numpy`, `scipy`, `Pillow`, `cffi`, etc.).

On Windows, this directory is typically empty in virtual environments because:
- Python C headers are inherited from the base Python 3.12 installation at `C:\Users\fa373\AppData\Local\Programs\Python\Python312\Include\`
- The virtual environment's `Include/` only needs content when custom C extensions are compiled inside the venv itself.

---

## ⚙️ Virtual Environment Configuration

| Property | Value |
|---|---|
| **Python Version** | 3.12.4 |
| **Environment Type** | Python Virtual Environment (`venv`) |
| **Config File** | `venv/pyvenv.cfg` |
| **Installed Packages** | See `venv/Lib/site-packages/` |
| **Activation (Windows)** | `.\venv\Scripts\Activate.ps1` |
| **Activation (Unix/Mac)** | `source venv/bin/activate` |

---

## 📦 Key Installed Packages (in `venv/Lib/site-packages/`)

| Package | Version | Purpose |
|---|---|---|
| `pandas` | 3.1.1 | Tabular data manipulation |
| `numpy` | 2.5.4 | Numerical array computations |
| `scikit-learn` | 1.9.1 | Machine learning algorithms & preprocessing |
| `matplotlib` | 3.11.2 | Static data visualization |
| `seaborn` | 0.13.2 | Statistical visualization |
| `streamlit` | 1.67.0 | Interactive web application framework |
| `altair` | 6.3.0 | Declarative chart visualizations |
| `pyarrow` | 26.0.1 | Parquet file I/O |
| `scipy` | 1.18.1 | Scientific computing |
| `joblib` | 1.6.0 | Model serialization |
| `ipykernel` | 7.4.0 | Jupyter kernel support |
| `jupyterlab` | 4.6.6 | Notebook IDE |

### Packages Recommended for Install (not yet in venv)
```bash
pip install xgboost lightgbm sentence-transformers nltk spacy pypdf python-docx plotly
```

---

## ⚠️ Do Not Modify
This folder and all subfolders in `venv/` are automatically managed by Python's `venv` module.
**Do not manually add, remove, or edit files inside `venv/`.**
To install new packages, use:
```powershell
.\venv\Scripts\pip.exe install <package-name>
```
