$upscalePython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $upscalePython -PathType Leaf)) {
    throw 'Create the repository .venv with Python 3.12 before running upscale_tools.'
}

& $upscalePython (Join-Path $PSScriptRoot 'main.py') @args
exit $LASTEXITCODE
