$ErrorActionPreference = "Stop"

$port = if ($env:BLF_PORT) { $env:BLF_PORT } else { "8000" }
$hostName = if ($env:BLF_HOST) { $env:BLF_HOST } else { "127.0.0.1" }
$backend = if ($env:BLF_BACKEND) { $env:BLF_BACKEND } else { "demo" }
$python = if ($env:BLF_PYTHON) { $env:BLF_PYTHON } else { "python" }

$env:PYTHONPATH = "src"
& $python -m bias_localization_framework.cli serve --backend $backend --host $hostName --port ([int]$port)

