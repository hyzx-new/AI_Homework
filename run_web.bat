@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [提示] 未找到 .venv，正在使用 D:\anaconda3\python.exe 创建独立环境...
    D:\anaconda3\python.exe -m venv .venv
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\python.exe -m pip install -r requirements.txt
)
echo.
echo 智能综合助手网页正在启动:
echo http://127.0.0.1:5004
echo.
.venv\Scripts\python.exe web_app.py --host 127.0.0.1 --port 5004
pause
