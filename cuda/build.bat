@echo off
rem build.bat - compiles svcuda.exe next to this file. Run it in cmd or through ssh.
rem If Visual Studio is in a different folder, change the vcvars64.bat path.
call "C:\Program Files (x86)\Microsoft Visual Studio\2017\BuildTools\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
"%CUDA_PATH_V12_5%\bin\nvcc" -O3 -std=c++17 -arch=sm_86 -o "%~dp0svcuda.exe" "%~dp0svcuda.cu" || exit /b 1
"%CUDA_PATH_V12_5%\bin\nvcc" -O3 -std=c++17 -arch=sm_86 -DSV_SYNCWARP -o "%~dp0svcuda_sync.exe" "%~dp0svcuda.cu"
