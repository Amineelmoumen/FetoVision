<#
  FetoVision - installation de l'environnement de developpement (Windows 10/11)

  Usage : double-clic sur setup_windows.bat (recommande), ou
    powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 [-Cpu] [-SkipFrontend] [-WithData]

  Ce que fait le script (sans droits administrateur, relancable sans risque) :
    1. recupere uv (gestionnaire Python rapide) dans .tools\uv si absent
    2. installe Python 3.12 (gere par uv) et cree l'environnement .venv
    3. detecte le GPU NVIDIA et installe PyTorch avec la bonne version CUDA (sinon CPU)
    4. installe les dependances verrouillees (requirements\lock-windows.txt) + le projet
    5. configure nnU-Net (variables utilisateur), .env, noyau Jupyter
    6. installe le frontend (Node.js portable dans .tools\node si besoin)
    7. initialise Git + DVC, lance les tests et ecrit logs\check_env.txt
  Journal complet : logs\setup.log
#>
param(
    [switch]$Cpu,
    [switch]$SkipFrontend,
    [switch]$WithData,
    [string]$PythonVersion = "3.12"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
# Sorties des outils en UTF-8 (accents corrects dans la console et le journal)
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
try { [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false) } catch { }

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Tools = Join-Path $Root ".tools"
$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir, $Tools | Out-Null
$LogFile = Join-Path $LogDir "setup.log"
$Utf8 = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($LogFile, "", $Utf8)
$Py = Join-Path $Root ".venv\Scripts\python.exe"

function Log([string]$Message, [string]$Color = "Gray") {
    $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $Message
    Write-Host $line -ForegroundColor $Color
    [System.IO.File]::AppendAllText($LogFile, $line + "`r`n", $Utf8)
}

function Step([string]$Title) {
    Log ""
    Log "==> $Title" "Cyan"
}

# Lance une commande externe, recopie sa sortie dans le journal, renvoie le code de sortie.
function Invoke-Logged([string]$Exe, [string[]]$Arguments) {
    Log ("$ " + (Split-Path -Leaf $Exe) + " " + ($Arguments -join " ")) "DarkGray"
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $Exe @Arguments 2>&1 | ForEach-Object {
        $text = "$_"
        Write-Host "    $text"
        [System.IO.File]::AppendAllText($LogFile, "    " + $text + "`r`n", $Utf8)
    }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $previous
    return $code
}

function Run([string]$Exe, [string[]]$Arguments) {
    $code = Invoke-Logged $Exe $Arguments
    if ($code -ne 0) { throw "La commande a echoue (code $code) : $(Split-Path -Leaf $Exe) $($Arguments -join ' ')" }
}

function Get-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $dir = Join-Path $Tools "uv"
    $existing = Get-ChildItem -Path $dir -Recurse -Filter uv.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($existing) { return $existing.FullName }
    Log "Telechargement de uv dans .tools\uv (sans droits administrateur)..."
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    try {
        $zip = Join-Path $env:TEMP "uv-x86_64-pc-windows-msvc.zip"
        Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip
        Expand-Archive -Path $zip -DestinationPath $dir -Force
        Remove-Item $zip -Force
    } catch {
        Log "Archive GitHub indisponible ($($_.Exception.Message)) : installeur officiel." "Yellow"
        $env:UV_INSTALL_DIR = $dir
        $env:UV_NO_MODIFY_PATH = "1"
        Invoke-RestMethod "https://astral.sh/uv/install.ps1" | Invoke-Expression | Out-Null
    }
    $exe = Get-ChildItem -Path $dir -Recurse -Filter uv.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $exe) { throw "Impossible d'installer uv." }
    return $exe.FullName
}

function Get-NvidiaInfo {
    $smi = (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
    $path = if ($smi) { $smi.Source } else { Join-Path $env:SystemRoot "System32\nvidia-smi.exe" }
    if (-not (Test-Path $path)) { return $null }
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $header = (& $path 2>$null | Out-String)
    $query = (& $path "--query-gpu=name,driver_version,memory.total" "--format=csv,noheader" 2>$null | Select-Object -First 1)
    $capability = (& $path "--query-gpu=compute_cap" "--format=csv,noheader" 2>$null | Select-Object -First 1)
    $ErrorActionPreference = $previous
    if (-not $query) { return $null }
    $cuda = 0
    if ($header -match "CUDA Version:\s*([0-9]+)\.([0-9]+)") { $cuda = [int]$Matches[1] * 10 + [int]$Matches[2] }
    $cc = 0
    if ("$capability" -match "^\s*([0-9]+)\.([0-9]+)") { $cc = [int]$Matches[1] * 10 + [int]$Matches[2] }
    $parts = "$query".Split(",")
    return [pscustomobject]@{
        Name = $parts[0].Trim(); Driver = $parts[1].Trim(); Memory = $parts[2].Trim(); Cuda = $cuda; ComputeCap = $cc
    }
}

function Test-TorchCuda {
    $code = Invoke-Logged $Py @("-c", "import torch,sys; ok=torch.cuda.is_available() and float((torch.ones(4,device='cuda')*2).sum())==8.0; print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'GPU OK' if ok else 'GPU NON UTILISABLE'); sys.exit(0 if ok else 3)")
    return ($code -eq 0)
}

function Install-Torch($Uv, $Gpu) {
    # torch >= 2.8 (MONAI) et pas 2.9.x (exclu par nnU-Net)
    $spec = @("torch>=2.8,!=2.9.*", "torchvision")
    $reinstall = @("--reinstall-package", "torch", "--reinstall-package", "torchvision")
    if ($Gpu -and -not $Cpu) {
        # variantes CUDA de PyTorch, de la plus recente a la plus ancienne, limitees par le pilote
        $tags = @(132, 130, 129, 128, 126, 124, 121, 118) | Where-Object { $_ -le $Gpu.Cuda }
        # GPU anciens : les builds CUDA recents n'incluent plus leur architecture
        if ($Gpu.ComputeCap -gt 0 -and $Gpu.ComputeCap -lt 70) { $tags = $tags | Where-Object { $_ -le 126 } }
        elseif ($Gpu.ComputeCap -gt 0 -and $Gpu.ComputeCap -lt 75) { $tags = $tags | Where-Object { $_ -le 128 } }
        foreach ($tag in $tags) {
            Log "Essai de PyTorch CUDA $([math]::Floor($tag / 10)).$($tag % 10) (cu$tag)..."
            $uvArgs = @("pip", "install", "--python", $Py) + $spec + $reinstall + @("--torch-backend", "cu$tag")
            if ((Invoke-Logged $Uv $uvArgs) -ne 0) { Log "Pas de build compatible pour cu$tag." "Yellow"; continue }
            if (Test-TorchCuda) { return "CUDA (cu$tag)" }
            Log "Le GPU n'est pas utilisable avec cu$tag : essai suivant." "Yellow"
        }
        Log "Aucune version CUDA de PyTorch ne fonctionne : installation CPU. Mettez a jour le pilote NVIDIA puis relancez le setup." "Yellow"
    }
    Run $Uv (@("pip", "install", "--python", $Py) + $spec + $reinstall + @("--torch-backend", "cpu"))
    $null = Invoke-Logged $Py @("-c", "import torch; print('torch', torch.__version__, '(CPU)')")
    return "CPU"
}

function Get-GitEmail([string]$Git) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $email = (& $Git config user.email 2>$null)
    $ErrorActionPreference = $previous
    return "$email".Trim()
}

function Test-NodeVersion([string]$Version) {
    $v = [version]($Version.Trim().TrimStart("v"))
    return (($v.Major -eq 20 -and $v.Minor -ge 19) -or ($v.Major -eq 22 -and $v.Minor -ge 12) -or $v.Major -ge 23)
}

function Get-Npm {
    $node = Get-Command node -ErrorAction SilentlyContinue
    if ($node) {
        $version = (& $node.Source --version)
        if (Test-NodeVersion $version) {
            Log "Node.js $version detecte."
            $npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
            if ($npm) { return $npm.Source }
        } else {
            Log "Node.js $version trop ancien pour Vite 8 (20.19+ ou 22.12+ requis) : Node portable." "Yellow"
        }
    }
    $dir = Join-Path $Tools "node"
    $npmLocal = Join-Path $dir "npm.cmd"
    if (-not (Test-Path $npmLocal)) {
        $index = Invoke-RestMethod "https://nodejs.org/dist/index.json"
        $lts = $index | Where-Object { $_.lts -and ($_.files -contains "win-x64-zip") } | Select-Object -First 1
        $name = "node-$($lts.version)-win-x64"
        Log "Telechargement de Node.js $($lts.version) LTS portable dans .tools\node..."
        $zip = Join-Path $env:TEMP "$name.zip"
        Invoke-WebRequest -UseBasicParsing -Uri "https://nodejs.org/dist/$($lts.version)/$name.zip" -OutFile $zip
        Expand-Archive -Path $zip -DestinationPath $Tools -Force
        Remove-Item $zip -Force
        if (Test-Path $dir) { Remove-Item $dir -Recurse -Force }
        Rename-Item -Path (Join-Path $Tools $name) -NewName "node"
    }
    $env:Path = "$dir;$env:Path"
    return $npmLocal
}

function New-Secret {
    $bytes = New-Object byte[] 32
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    return ([System.BitConverter]::ToString($bytes)).Replace("-", "").ToLower()
}

$Summary = [ordered]@{}
try {
    Step "Systeme"
    Log ("Windows : " + [System.Environment]::OSVersion.VersionString + " | machine : " + $env:COMPUTERNAME)
    Log ("Projet  : " + $Root)
    if ($Root -match "\s" -or $Root -match "[^\x00-\x7F]") {
        Log "Attention : le chemin contient des espaces ou des accents (nnU-Net peut mal le supporter)." "Yellow"
    }

    Step "uv (gestionnaire de paquets Python)"
    $Uv = Get-Uv
    Run $Uv @("--version")

    Step "Python $PythonVersion et environnement virtuel .venv"
    if (-not (Test-Path $Py)) {
        Run $Uv @("python", "install", $PythonVersion)
        Run $Uv @("venv", ".venv", "--python", $PythonVersion, "--managed-python", "--seed")
    } else {
        Log "Environnement .venv existant : conserve."
    }
    Run $Py @("--version")

    Step "GPU et PyTorch"
    $Gpu = Get-NvidiaInfo
    if ($Gpu) {
        Log "GPU : $($Gpu.Name) | pilote $($Gpu.Driver) | $($Gpu.Memory) | CUDA max $([math]::Floor($Gpu.Cuda / 10)).$($Gpu.Cuda % 10) | capacite $($Gpu.ComputeCap / 10)"
    } else {
        Log "Aucun GPU NVIDIA detecte : PyTorch CPU (suffisant pour developper et tester)." "Yellow"
    }
    $torchReady = $false
    if (-not $Cpu) {
        Log "Verification d'un PyTorch deja installe (une erreur ici est normale au premier lancement)..."
        if ($Gpu) { $torchReady = Test-TorchCuda }
        else { $torchReady = ((Invoke-Logged $Py @("-c", "import torch, torchvision; print('torch', torch.__version__)")) -eq 0) }
    }
    if ($torchReady) {
        Log "PyTorch deja installe et fonctionnel : conserve."
        $Summary["PyTorch"] = "deja installe"
    } else {
        $Summary["PyTorch"] = Install-Torch $Uv $Gpu
    }

    Step "Dependances Python verrouillees"
    Run $Uv @("pip", "install", "--python", $Py, "--no-deps", "-r", "requirements\lock-windows.txt")
    Run $Uv @("pip", "install", "--python", $Py, "--no-deps", "-e", ".")

    Step "nnU-Net, .env et Jupyter"
    foreach ($pair in @(@("nnUNet_raw", "data\nnunet\raw"), @("nnUNet_preprocessed", "data\nnunet\preprocessed"), @("nnUNet_results", "data\nnunet\results"))) {
        $dir = Join-Path $Root $pair[1]
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        [Environment]::SetEnvironmentVariable($pair[0], $dir, "User")
        Set-Item -Path ("Env:" + $pair[0]) -Value $dir
        Log "$($pair[0]) = $dir"
    }
    $envFile = Join-Path $Root ".env"
    if (-not (Test-Path $envFile)) {
        $content = [System.IO.File]::ReadAllText((Join-Path $Root ".env.example"), $Utf8)
        $content = $content.Replace("JWT_SECRET=a-remplacer", "JWT_SECRET=" + (New-Secret))
        [System.IO.File]::WriteAllText($envFile, $content, $Utf8)
        Log ".env cree (secret JWT aleatoire)."
    }
    $null = Invoke-Logged $Py @("-m", "ipykernel", "install", "--user", "--name", "fetovision", "--display-name", "Python (FetoVision)")

    if (-not $SkipFrontend) {
        Step "Frontend (React + Vite)"
        $Npm = Get-Npm
        Push-Location (Join-Path $Root "frontend")
        try { Run $Npm @("install", "--no-fund", "--no-audit") } finally { Pop-Location }
        $Summary["Frontend"] = "ok"
    }

    Step "Git et DVC"
    $git = Get-Command git -ErrorAction SilentlyContinue
    if (-not $git) {
        Log "Git absent : installez Git for Windows (https://git-scm.com) pour travailler en equipe." "Yellow"
    } elseif (-not (Test-Path (Join-Path $Root ".git"))) {
        Run $git.Source @("init", "-b", "main")
        $null = Invoke-Logged $Py @("-m", "dvc", "init", "-q")
        if (Get-GitEmail $git.Source) {
            Run $git.Source @("add", "-A")
            Run $git.Source @("commit", "-q", "-m", "Initialisation du projet FetoVision", "-m", "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`nClaude-Session: https://claude.ai/code/session_01FY4XVuV75NrNNRkgaTFwrw")
            Log "Depot Git cree avec un premier commit."
        } else {
            Log "Depot Git cree. Configurez votre identite (git config --global user.name / user.email) puis faites le premier commit." "Yellow"
        }
    } else {
        Log "Depot Git existant : inchange."
    }

    if ($WithData) {
        Step "Jeux de donnees publics (HC18, FETAL_PLANES_DB, Afrique : environ 2,3 Go)"
        Run $Py @("scripts\download_data.py")
    }

    Step "Verification"
    $testCode = Invoke-Logged $Py @("-m", "pytest", "-q", "-m", "not slow", "-p", "no:cacheprovider")
    $Summary["Tests"] = if ($testCode -eq 0) { "ok" } else { "echec (voir le journal)" }
    $null = Invoke-Logged $Py @("scripts\check_env.py", "--report", "logs\check_env.txt")

    Log ""
    foreach ($k in $Summary.Keys) { Log ("{0,-10} : {1}" -f $k, $Summary[$k]) "Green" }
    Log "SETUP_STATUS=OK" "Green"
    exit 0
} catch {
    Log ("ERREUR : " + $_.Exception.Message) "Red"
    Log "SETUP_STATUS=FAILED" "Red"
    exit 1
}
