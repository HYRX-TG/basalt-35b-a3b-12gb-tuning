@echo off
chcp 65001 >nul
title Basalt Qwen4-35B-A3B (12GB)
cd /d "D:\basalt\basalt-v0.8.0-windows-x64"

echo ================================================
echo   Basalt Qwen4-35B-A3B-abliterated  12GB 档
echo   http://127.0.0.1:8080/v1   model=Qwen4-35B-A3B
echo ================================================
echo.

python -m serve.server ^
  --model "D:\basalt\models\Qwen4-35B-A3B-abliterated-NVFP4.basalt" ^
  --engine-bin "D:\basalt\basalt-v0.8.0-windows-x64\bin\basalt.exe" ^
  --alias "Qwen4-35B-A3B" ^
  --port 8080 ^
  --kv int8 --kv-resident 20480 --max-context 262144 ^
  --vram-reserve-mib 300 --resident-budget-gib 9 --ram-reserve-mib 512 ^
  --ple-io direct ^
  > "D:\basalt\logs\serve-35b-a3b-12gb.log" 2>&1

echo Server exited. Log: D:\basalt\logs\serve-35b-a3b-12gb.log
pause
