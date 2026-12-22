@echo off
REM Double-click to start. Before this: open XAMPP Control Panel and START MySQL.
cd /d "%~dp0"
if not exist venv (
    echo Creating virtual environment ...
    py -m venv venv
)
call venv\Scripts\activate
echo Installing packages (first time takes a few minutes) ...
pip install -r requirements.txt
echo.
echo Starting the app. Open http://127.0.0.1:5000 in your browser.
python app.py
pause
