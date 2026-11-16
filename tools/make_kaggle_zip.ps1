# Package the code (no data, no models, no runs) as kaggle/datamate-code.zip for Kaggle.
[CmdletBinding()]
param(
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$rootDir = (Resolve-Path "$scriptDir/..").Path

if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $outFolder = Join-Path $rootDir "kaggle"
} else {
    $outFolder = $OutputDir
}

if (-not (Test-Path $outFolder)) {
    New-Item -ItemType Directory -Path $outFolder -Force | Out-Null
}

$zipPath = Join-Path $outFolder "datamate-code.zip"

if (Test-Path $zipPath) {
    Remove-Item $zipPath -Force
}

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

Write-Host "Creating archive: $zipPath"

$zip = [System.IO.Compression.ZipFile]::Open($zipPath, [System.IO.Compression.ZipArchiveMode]::Create)

$filesToAdd = [System.Collections.Generic.List[string]]::new()

# Directories to include recursively
$dirs = @('src', 'configs', 'eval', 'tools', 'tests', 'training_code/data_generation')
foreach ($d in $dirs) {
    $fullDir = Join-Path $rootDir $d
    if (Test-Path $fullDir) {
        $items = Get-ChildItem -Path $fullDir -Recurse -File
        foreach ($item in $items) {
            $rel = $item.FullName.Substring($rootDir.Length + 1).Replace('\', '/')
            if ($rel -notmatch '(^|/)__pycache__(/|$)' -and $rel -notmatch '\.pyc$') {
                $filesToAdd.Add($rel)
            }
        }
    } else {
        Write-Warning "Directory not found: $d"
    }
}

# Specific files
$singles = @(
    'research/experiments/intents.py',
    'README.md',
    'predict.sh'
)
foreach ($s in $singles) {
    $fullS = Join-Path $rootDir $s
    if (Test-Path $fullS) {
        $filesToAdd.Add($s.Replace('\', '/'))
    } else {
        Write-Warning "File not found: $s"
    }
}

# Offline pattern files
$offlineDir = Join-Path $rootDir "offline"
if (Test-Path $offlineDir) {
    $offlineItems = Get-ChildItem -Path $offlineDir -File
    foreach ($item in $offlineItems) {
        if ($item.Name -like '*.in' -or $item.Name -like '*.lock' -or $item.Name -eq 'README.md') {
            $rel = $item.FullName.Substring($rootDir.Length + 1).Replace('\', '/')
            $filesToAdd.Add($rel)
        }
    }
}

# Sort and deduplicate
$sortedFiles = $filesToAdd | Select-Object -Unique | Sort-Object

Write-Host "Adding $($sortedFiles.Count) files into zip..."

foreach ($relPath in $sortedFiles) {
    $fullPath = Join-Path $rootDir $relPath
    # Force forward slashes in zip entry name for Linux compatibility
    $entryName = $relPath.Replace('\', '/')
    [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
        $zip,
        $fullPath,
        $entryName,
        [System.IO.Compression.CompressionLevel]::Optimal
    ) | Out-Null
}

$zip.Dispose()

$zipItem = Get-Item $zipPath
$sizeKB = [math]::Round($zipItem.Length / 1KB, 2)
$sizeMB = [math]::Round($zipItem.Length / 1MB, 2)

Write-Host "Successfully created $zipPath"
Write-Host "Total files: $($sortedFiles.Count)"
Write-Host "Archive size: $sizeKB KB ($sizeMB MB)"
