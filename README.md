# NeuTTS Express

[![Model](https://img.shields.io/badge/🤗%20Hugging%20Face-blue)](https://huggingface.co/BarryFutureman/NeuTTS-Express)
[![Project Page](https://img.shields.io/badge/%20Project%20Page-coming%20soon-darkcyan)]()
[![Paper](https://img.shields.io/badge/%20Read%20the%20Paper%20(unpublished)%20-darkcyan)](https://drive.google.com/file/d/1whNPciIn5dOZd9fLT_XwRfnHznegbAA7/view?usp=sharing)

- Compact model size (0.5B)
- Emotional and paralinguistic controls via \(tags\)
- Supports streaming for low-latency use cases
- Instant voice cloning

Supported tags: `(neutral)`, `(happy)`, `(sad)`, `(angry)`, `(surprised)`, `(disgusted)`, `(fearful)`, `(giggle)`, `(gasp)`, `(exhale)`, `(laugh)`, `(chuckle)`, `(sign)`

```python
from neuttsair.neutts_simple import NeuTTSAir
import soundfile as sf

tts = NeuTTSAir(backbone_repo="BarryFutureman/NeuTTS-Express", backbone_device="cuda",
                codec_repo="neuphonic/distill-neucodec", codec_device="cuda")
input_text = "I just got the best news ever (giggle), and I couldn't be happier!"
start_time = time.time()
wav = tts.infer(input_text)
end_time = time.time()

sf.write("output.wav", wav, 24000)
```

Higher `temperature`, `top-p`, `top-k` is recommended.

## Get Started

1. **Clone Git Repo**

   ```bash
   git clone https://github.com/BarryFutureman/NeuTTS-Express.git
   ```

2. **Install `espeak` (required dependency)**

   Please refer to the following link for instructions on how to install `espeak`:

   https://github.com/espeak-ng/espeak-ng/blob/master/docs/guide.md

   ```bash
   # Mac OS
   brew install espeak

   # Ubuntu/Debian
   sudo apt install espeak
   ```

   Mac users may need to put the following lines at the top of the neutts.py file.

   ```python
   from phonemizer.backend.espeak.wrapper import EspeakWrapper
   _ESPEAK_LIBRARY = '/opt/homebrew/Cellar/espeak/1.48.04_1/lib/libespeak.1.1.48.dylib'  #use the Path to the library.
   EspeakWrapper.set_library(_ESPEAK_LIBRARY)
   ```

   Windows users may need to run (see https://github.com/bootphon/phonemizer/issues/163)

   ```pwsh
   $env:PHONEMIZER_ESPEAK_LIBRARY = "c:\Program Files\eSpeak NG\libespeak-ng.dll"
   $env:PHONEMIZER_ESPEAK_PATH = "c:\Program Files\eSpeak NG"
   setx PHONEMIZER_ESPEAK_LIBRARY "c:\Program Files\eSpeak NG\libespeak-ng.dll"
   setx PHONEMIZER_ESPEAK_PATH "c:\Program Files\eSpeak NG"
   ```

3. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Model

Run the basic example script to synthesize speech:

```bash
python -m demo_webui.py
```

## Disclaimer

Don't use this model to do bad things… pretty please.
