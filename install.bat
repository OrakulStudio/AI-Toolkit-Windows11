@echo off
chcp 65001 > nul
echo =================================================================
echo       AI-TOOLKIT (ORAKUL STUDIO) - AUTO SETUP
echo =================================================================
echo.
echo [1/5] Creating Python 3.12 environment (venv_312)...
uv venv venv_312 --python 3.12 --clear

echo.
echo [2/5] Installing PyTorch CUDA 12.6 (~2.5-3 GB)...
uv pip install --python venv_312\Scripts\python.exe --no-cache-dir torch==2.14.1 torchvision==0.29.1 torchaudio --index-url https://download.pytorch.org/whl/cu126

echo.
echo [3/5] Installing dependencies from requirements.txt...
echo setuptools^>=77.0.3> "%TEMP%\orakul_overrides.txt"
uv pip install --python venv_312\Scripts\python.exe --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match --override "%TEMP%\orakul_overrides.txt"
set ERR=%errorlevel%
del /q "%TEMP%\orakul_overrides.txt" > nul 2>&1
if %ERR% neq 0 (
    echo [!] Dependency install failed!
    pause
    exit /b 1
)

echo.
echo [4/5] Hugging Face Model Cache Folder (HF_HOME)
echo Enter full folder path on your desired drive:
:ask_hf
set "USER_HF="
set /p USER_HF="Cache path: "
if "%USER_HF%"=="" (
    echo [!] Path cannot be empty.
    goto ask_hf
)
set "USER_HF=%USER_HF:"=%"

if not exist "%USER_HF%" (
    mkdir "%USER_HF%" > nul 2>&1
)

if exist "%USER_HF%" (
    findstr /v /i /b "HF_HOME=" .env > .env.tmp 2> nul
    >> .env.tmp echo HF_HOME=%USER_HF%
    move /y .env.tmp .env > nul
    echo [+] HF_HOME saved to .env: %USER_HF%
) else (
    echo [!] Failed to create folder "%USER_HF%".
    goto ask_hf
)

echo.
echo [5/5] Checking CUDA...
venv_312\Scripts\python.exe -c "import torch, torchaudio; print('Torch:', torch.__version__, '| Audio:', torchaudio.__version__, '| CUDA:', torch.cuda.is_available())"

echo.
echo =================================================================
echo [+] Setup completed!
echo [+] You can now launch OrakulStudio.exe
echo =================================================================
pause > nul