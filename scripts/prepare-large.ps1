# Optional second model for the paired development sample.
$ErrorActionPreference = 'Stop'
$dest = 'data/pilot/1.7b.gguf'
$sha = '061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a'
if (!(Test-Path -LiteralPath $dest)) {
    Invoke-WebRequest 'https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/90862c4b9d2787eaed51d12237eafdfe7c5f6077/Qwen3-1.7B-Q8_0.gguf' -OutFile "$dest.part"
    if ((Get-FileHash "$dest.part").Hash -ne $sha) { throw 'Incorrect model checksum' }
    Move-Item -LiteralPath "$dest.part" -Destination $dest
}
if ((Get-FileHash $dest).Hash -ne $sha) { throw 'Incorrect model checksum' }
