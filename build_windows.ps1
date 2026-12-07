$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$OutDll = Join-Path $Root "python\koszul4d_qec\koszul4d_qec.dll"
$Src = Join-Path $Root "src\koszul4d_c_api.cpp"
$Inc = Join-Path $Root "include"

if (Get-Command clang++ -ErrorAction SilentlyContinue) {
    Write-Host "Building koszul4d_qec.dll with clang++..."
    & clang++ -O3 -std=c++20 -shared -I"$Inc" "$Src" -o "$OutDll"
} elseif (Get-Command g++ -ErrorAction SilentlyContinue) {
    Write-Host "Building koszul4d_qec.dll with g++ (-static)..."
    & g++ -O3 -std=c++20 -shared -static -pthread -I"$Inc" "$Src" -o "$OutDll"
} else {
    throw "No C++20 compiler (clang++ or g++) found in PATH."
}

if ($LASTEXITCODE -ne 0) {
    throw "Compilation failed with exit code $LASTEXITCODE"
}
Write-Host "Built $OutDll successfully."
