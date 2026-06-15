@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [提示] 未找到 .venv，正在使用 D:\anaconda3\python.exe 创建独立环境...
    D:\anaconda3\python.exe -m venv .venv
)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run_demo.py
echo.
echo 演示运行完成，可双击 run_web.bat 打开网页。
pause
