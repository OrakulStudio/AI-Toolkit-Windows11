@echo off
chcp 65001 > nul
cd /d "%~dp0"
title ORAKUL STUDIO - VIKING TRAIN HUB RU

call "venv_312\Scripts\activate.bat"
venv_312\Scripts\python.exe -m pip install -q rich pyyaml
venv_312\Scripts\python.exe viking_train_hub_ru.py

if errorlevel 1 pause