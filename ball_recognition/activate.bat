@echo off
setlocal enabledelayedexpansion
set "scriptPath=%~dp0"
set "scriptPath=!scriptPath:~0,-1!"
for %%F in ("!scriptPath!") do set "folderName=%%~nxF"
echo Activating Conda environment: !folderName!
call conda activate "!folderName!"

rem clink autorun install -- --quiet > nul 2>&1
cmd /k