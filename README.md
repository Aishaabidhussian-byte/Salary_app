# Employee Salary Predictor

A Streamlit app that estimates annual salary from employee details. It loads three separate pre-trained artifacts from this folder: `salary_model.joblib`, `encoder.joblib`, and `scaler.joblib`.

## Setup and run (PowerShell)

Run these commands from the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, enable script execution for the current terminal session and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Keep the three `.joblib` files beside `app.py`. The app applies the categorical encoder, combines its output with the numeric inputs, scales the combined features, and then predicts salary. Install compatible scikit-learn versions for the artifacts used in training.
