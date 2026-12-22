# Windows x64. Run from repository root.
$ErrorActionPreference = 'Stop'
$root = Join-Path (Get-Location) 'data/pilot'
New-Item -ItemType Directory -Force $root | Out-Null
function Get-VerifiedPilotFile($url, $name, $sha) {
    $file = Join-Path $root $name
    if (!(Test-Path -LiteralPath $file)) {
        Invoke-WebRequest $url -OutFile "$file.part"
        if ((Get-FileHash "$file.part").Hash -ne $sha) { throw "Checksum mismatch for $name" }
        Move-Item -LiteralPath "$file.part" -Destination $file
    }
    if ((Get-FileHash $file).Hash -ne $sha) { throw "Checksum mismatch for $name" }
}
Get-VerifiedPilotFile 'https://github.com/ggml-org/llama.cpp/releases/download/b13435/llama-b13435-bin-win-cpu-x64.zip' 'llama.zip' '370cb8d2d0c1735a5fb83eec6d4a6916f39566b9fbb864baee9f0d409b47189c'
if (!(Test-Path "$root/llama")) {
    Expand-Archive -LiteralPath "$root/llama.zip" -DestinationPath "$root/llama"
}
Get-VerifiedPilotFile 'https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf' 'model.gguf' '9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'
