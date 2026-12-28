@echo off
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
  py -3.11 -m venv venv 2>nul || py -3.10 -m venv venv 2>nul || python -m venv venv || goto fail
)
if not exist venv\ready.txt (
  echo First run: installing. This needs internet and takes several minutes.
  venv\Scripts\python -m pip install -r requirements.txt || goto fail
  venv\Scripts\python setup_offline.py || goto fail
  echo ok> venv\ready.txt
)
start "" cmd /c "timeout /t 8 >nul & start http://127.0.0.1:5000"
venv\Scripts\python app.py
:fail
echo.
echo Something failed. Use Python 3.10 or 3.11, check your internet, and run again.
pause
