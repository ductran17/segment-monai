@echo off
echo Running test with full output capture...
echo.

venv-local\Scripts\python.exe test_monai_basic.py 2>&1

echo.
echo Exit code: %ERRORLEVEL%
echo.
pause
