$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$OutDll = Join-Path $Root "python\koszul4d_qec\koszul4d_qec.dll"
$Src = Join-Path $Root "src\koszul4d_c_api.cpp"
$Inc = Join-Path $Root "include"

if (Get-Command clang++ -ErrorAction SilentlyContinue) {
    Write-Host "Building koszul4d_qec.dll with clang++ (-mavx2 -mfma)..."
    & clang++ -O3 -std=c++20 -mavx2 -mfma -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -shared -I"$Inc" "$Src" -o "$OutDll"
} elseif (Get-Command g++ -ErrorAction SilentlyContinue) {
    # MinGW g++ on Windows x64 lacks 32-byte AVX2 stack spill alignment (GCC bug #54412);
    # build portable 8-lane path cleanly with -static. Use clang++ for hardware AVX2 on Windows.
    Write-Host "Building koszul4d_qec.dll with MinGW g++ (portable 8-lane, -static)..."
    & g++ -O3 -std=c++20 -shared -static -pthread -I"$Inc" "$Src" -o "$OutDll"
} else {
    throw "No C++20 compiler (clang++ or g++) found in PATH."
}

if ($LASTEXITCODE -ne 0) {
    throw "Compilation failed with exit code $LASTEXITCODE"
}
Write-Host "Built $OutDll successfully."
