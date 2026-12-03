@echo off
cd /d "%~dp0\.."
call .venv\Scripts\activate.bat
python -m User.user_app
pause
