$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\.."
if (!$env:WEBNET_SEARCH_PROVIDER) { $env:WEBNET_SEARCH_PROVIDER = "searxng" }
if ($env:WEBNET_SEARCH_PROVIDER -eq "searxng" -and !$env:WEBNET_SEARXNG_URL) {
    $env:SEARXNG_SECRET = [guid]::NewGuid().ToString("N")
    docker compose --profile live up -d searxng
    if ($LASTEXITCODE) { throw "Start Docker Desktop and retry." }
}
& .\.venv313\Scripts\webnet.exe serve --port 8001
