@echo off
echo ===================================================
echo   Smart Knee System - Launcher
echo ===================================================
echo.

echo 1. Starting Ollama AI Service...
start "Ollama Service" cmd /c "ollama serve"
timeout /t 3 >nul

echo 2. Starting FastAPI Chatbot Server...
start "Smart Knee - Chatbot Server" cmd /k "call venv\Scripts\activate && python chatbot_server.py"
timeout /t 2 >nul

echo 3. Starting React Frontend Dashboard...
start "Smart Knee - Web Dashboard" cmd /k "cd frontend && npm run dev"

echo.
echo ===================================================
echo   All services have been launched in separate windows!
echo   Close the respective windows to stop services.
echo ===================================================
pause
