@echo off
rem Builds the Windows app: dist\FlightDelayChat\FlightDelayChat.exe
rem Uses its own Python environment (.venv-build), so your normal one is not changed.
setlocal
cd /d "%~dp0"

if not exist .venv-build\Scripts\python.exe python -m venv .venv-build || exit /b 1
.venv-build\Scripts\python -m pip install --disable-pip-version-check -r requirements-desktop.txt || exit /b 1

rem app.py is run by Streamlit as a file, so it and the modules it imports are listed by hand.
.venv-build\Scripts\python -m PyInstaller desktop.py --name FlightDelayChat --noconfirm --windowed ^
  --add-data "app.py;." --add-data "models;models" ^
  --hidden-import chatbot --hidden-import predictor ^
  --collect-all streamlit --collect-all lightgbm ^
  --exclude-module sklearn --exclude-module matplotlib --exclude-module tkinter || exit /b 1

.venv-build\Scripts\python collect_licenses.py dist\FlightDelayChat\THIRD_PARTY_LICENSES.txt || exit /b 1

echo.
echo Done. Open dist\FlightDelayChat\FlightDelayChat.exe
echo To share the app, zip the whole dist\FlightDelayChat folder.
