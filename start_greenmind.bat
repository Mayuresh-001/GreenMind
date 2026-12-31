@echo off
title GreenMind - Smart Waste AI
cd /d "%~dp0"

echo ========================================================
echo            GreenMind - Smart Waste AI
echo ========================================================
echo.
echo Starting local server on http://localhost:8080 ...
echo (Keep this command window open while using the app)
echo.

:: Check if persistent GreenMind backend is already running on port 8080
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:8080/api/health; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; exit 1" >nul 2>&1
if %errorlevel% equ 0 (
    echo GreenMind backend server is already running persistently on http://localhost:8080.
    start "" http://localhost:8080
    goto :eof
)

:: Wait 2 seconds so Python binds port 8080 before launching the browser
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://localhost:8080"

python -u server.py 8080
if %errorlevel% neq 0 (
    echo.
    echo server.py exited. Checking whether backend is already listening...
    powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:8080/api/health; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; exit 1" >nul 2>&1
    if %errorlevel% neq 0 (
        echo Backend unavailable; trying standard python http.server...
        python -m http.server 8080
    )
)

pause
