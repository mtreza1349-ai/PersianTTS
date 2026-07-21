# Persian TTS (Chatterbox)

Offline Persian text-to-speech Android app using
[`Thomcles/Chatterbox-TTS-Persian-Farsi`](https://huggingface.co/Thomcles/Chatterbox-TTS-Persian-Farsi)
on top of Resemble AI Chatterbox.

## Status

- Local Persian weights: `models/Chatterbox-TTS-Persian-Farsi/t3_fa.safetensors`
- PC synthesis script: `scripts/synthesize_fa.py`
- Android app: Kotlin + Jetpack Compose + ONNX Runtime
- Large ONNX model pack is downloaded once into the app (then offline)

License note: the Persian finetune is **CC BY-NC 4.0** (non-commercial).

## PC test (quality check)

```bash
cd /home/parham/projects/TTS
source .venv/bin/activate
python scripts/synthesize_fa.py --text "سلام دنیا"
```

## Android (GitHub build)

Push a tag to build and release an APK:

```bash
git tag v1.0.0
git push origin v1.0.0
```

GitHub Actions builds `app-debug.apk` and attaches it to the Release.

Then upload the ONNX model pack as Release tag `models-v1` (see `scripts/export_persian_onnx.sh`).

## Phone install

1. Open the GitHub Release on your phone
2. Download and install the APK (allow unknown sources)
3. First launch: tap **دانلود مدل**
4. Type Persian text → **تبدیل به صدا**
