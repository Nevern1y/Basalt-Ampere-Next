<#
.SYNOPSIS
    Downloads NVIDIA's official CUDA 13 cuBLAS runtime DLLs (cublas64_13.dll and
    cublasLt64_13.dll) and places them beside basalt.exe in .\bin\.

.DESCRIPTION
    Basalt-Ampere Windows release archives do not bundle NVIDIA proprietary DLLs.
    This helper fetches NVIDIA's official CUDA redistributable manifest, verifies
    the archive's SHA-256 checksum, extracts only cublas64_13.dll and
    cublasLt64_13.dll into .\bin\, and cleans up the temporary download.

.EXAMPLE
    .\tools\get-cublas.ps1

.EXAMPLE
    .\tools\get-cublas.ps1 -Check
#>
[CmdletBinding()]
param(
    [string]$CudaVersion = "13.0.2",
    [ValidateSet("x64", "arm64")]
    [string]$Arch = "x64",
    [string]$DestDir = "",
    [switch]$Check,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

if (-not $DestDir) {
    $root = Split-Path -Parent $PSScriptRoot
    $DestDir = Join-Path $root "bin"
}

$dlls = @("cublas64_13.dll", "cublasLt64_13.dll")
$existing = $dlls | Where-Object { Test-Path (Join-Path $DestDir $_) }

if ($existing.Count -eq $dlls.Count -and -not $Force) {
    Write-Host "cuBLAS 13 DLLs already present in $DestDir" -ForegroundColor Green
    exit 0
}

$baseUrl = "https://developer.download.nvidia.com/compute/cuda/redist"
$manifestUrl = "$baseUrl/redistrib_$CudaVersion.json"
$platformKey = if ($Arch -eq "arm64") { "windows-arm64" } else { "windows-x86_64" }

Write-Host "Fetching NVIDIA CUDA $CudaVersion redist manifest..."
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$manifest = Invoke-RestMethod -Uri $manifestUrl -UseBasicParsing

$entry = $manifest.libcublas.$platformKey
if (-not $entry -or -not $entry.relative_path -or -not $entry.sha256) {
    throw "libcublas entry for '$platformKey' not found in $manifestUrl"
}

$zipUrl = "$baseUrl/$($entry.relative_path)"
$expectedSha = $entry.sha256.ToLowerInvariant()
$sizeMiB = [math]::Round(([double]$entry.size) / 1MB, 1)

if ($Check) {
    Write-Host "Manifest OK: $zipUrl ($sizeMiB MiB, SHA-256 $expectedSha)"
    Write-Host "Destination: $DestDir (missing: $(($dlls | Where-Object { -not (Test-Path (Join-Path $DestDir $_)) }) -join ', '))"
    exit 0
}

if (-not (Test-Path $DestDir)) {
    New-Item -ItemType Directory -Path $DestDir -Force | Out-Null
}

$tempZip = Join-Path ([IO.Path]::GetTempPath()) ("basalt-libcublas-" + [guid]::NewGuid().ToString("N") + ".zip")

try {
    Write-Host "Downloading $($entry.relative_path) ($sizeMiB MiB)..."
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        & $curl.Source -fL --progress-bar -o $tempZip $zipUrl
        if ($LASTEXITCODE -ne 0) {
            throw "curl.exe failed with exit code $LASTEXITCODE"
        }
    } else {
        $prevProgress = $ProgressPreference
        $ProgressPreference = "SilentlyContinue"
        try {
            Invoke-WebRequest -Uri $zipUrl -OutFile $tempZip -UseBasicParsing
        } finally {
            $ProgressPreference = $prevProgress
        }
    }

    Write-Host "Verifying SHA-256..."
    $actualSha = (Get-FileHash -Path $tempZip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualSha -ne $expectedSha) {
        throw "SHA-256 mismatch: expected $expectedSha, got $actualSha"
    }

    Write-Host "Extracting $($dlls -join ', ') to $DestDir..."
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($tempZip)
    try {
        $extracted = @()
        foreach ($item in $zip.Entries) {
            $leaf = Split-Path -Leaf $item.FullName
            if ($dlls -contains $leaf) {
                $target = Join-Path $DestDir $leaf
                [IO.Compression.ZipFileExtensions]::ExtractToFile($item, $target, $true)
                $extracted += $leaf
            }
        }
    } finally {
        $zip.Dispose()
    }

    foreach ($dll in $dlls) {
        if ($extracted -notcontains $dll) {
            throw "Expected $dll inside archive, but it was not found"
        }
    }

    Write-Host "Installed $($dlls -join ', ') into $DestDir." -ForegroundColor Green
    Write-Host "Run .\bin\basalt.exe doctor to verify your GPU and runtime."
} finally {
    if (Test-Path $tempZip) {
        Remove-Item -Path $tempZip -Force -ErrorAction SilentlyContinue
    }
}
