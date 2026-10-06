# Install JARVIS's voice-stack packages and models onto D: (C: is nearly full).
# Safe to re-run: pip reinstalls the same pins, downloads skip existing files.
$ErrorActionPreference = "Stop"
$Stack = if ($env:JARVIS_STACK_DIR) { $env:JARVIS_STACK_DIR } else { "D:\jarvis-stack" }
$PyLib = Join-Path $Stack "pylib"
New-Item -ItemType Directory -Force $PyLib, (Join-Path $Stack "pip-cache") | Out-Null
$env:PIP_CACHE_DIR = Join-Path $Stack "pip-cache"
$env:PYTHONIOENCODING = "utf-8"

# One resolved list (2026-10-04, cp312 win_amd64), installed --no-deps so the
# numpy/torch/aiohttp already in the system site-packages are never duplicated.
$Packages = @(
  "praat-parselmouth==0.4.7", "noisereduce==3.0.3", "pyrnnoise==0.4.5", "librosa==1.0.0",
  "fastdtw==0.3.4", "demucs==4.1.0", "yt-dlp==2026.8.19", "shazamio==0.8.1",
  "shazamio_core==1.1.2", "aiofiles==23.2.1", "aiohttp-retry==2.9.1", "dataclass-factory==2.16",
  "pydub==0.25.1", "pycaw==20260927", "audiolab==0.5.2", "decorator==5.3.1", "lameenc==1.8.4",
  "lazy-loader==0.6", "msgpack==1.2.3", "numba==0.68.0", "llvmlite==0.50.0", "pooch==1.9.0",
  "soxr==1.1.0", "sphn==0.2.1", "humanize==4.16.0", "smart_open==8.0.2",
  # Song recognition v2 (exact track): YouTube Music catalogue + lyrics,
  # Devanagari -> Hinglish, fuzzy lyric matching. Resolved 2026-10-04.
  "ytmusicapi==1.12.3", "indic_transliteration==2.3.82", "RapidFuzz==3.14.6",
  "backports.functools-lru-cache==2.0.0", "roman==5.2", "toml==0.10.2"
)
python -m pip install --quiet --no-deps --target $PyLib @Packages

# A .pth file in the system site-packages appends D:\jarvis-stack\pylib to sys.path.
$Site = python -c "import site; print(site.getsitepackages()[-1])"
Set-Content -Encoding ascii -Path (Join-Path $Site "jarvis-stack.pth") -Value $PyLib

$WeDir = Join-Path $Stack "voice\models\wespeaker"
New-Item -ItemType Directory -Force $WeDir | Out-Null
$Onnx = Join-Path $WeDir "voxceleb_resnet34_LM.onnx"
if (-not (Test-Path $Onnx)) {
  Invoke-WebRequest "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/main/voxceleb_resnet34_LM.onnx" -OutFile $Onnx
}

$Corpus = Join-Path $Stack "corpora\LibriSpeech\test-clean"
if (-not (Test-Path $Corpus)) {
  $Tar = Join-Path $Stack "corpora\test-clean.tar.gz"
  New-Item -ItemType Directory -Force (Split-Path $Tar) | Out-Null
  Invoke-WebRequest "https://www.openslr.org/resources/12/test-clean.tar.gz" -OutFile $Tar
  tar -xzf $Tar -C (Split-Path $Tar)
  Remove-Item $Tar
}

python -c "import parselmouth, pyrnnoise, librosa, fastdtw, demucs, yt_dlp, shazamio, pycaw; print('voice stack OK')"
