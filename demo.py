import os
import time

# os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = r"c:\Program Files\eSpeak NG\libespeak-ng.dll"
# os.environ["PHONEMIZER_ESPEAK_PATH"] = r"c:\Program Files\eSpeak NG"

from neuttsair.neutts import NeuTTSAir
import soundfile as sf
# from transformers import AutoFeatureExtractor, HubertModel, Wav2Vec2BertModel

tts = NeuTTSAir(backbone_repo="BarryFutureman/NeuTTS-Express", backbone_device="cuda",
                codec_repo="neuphonic/distill-neucodec", codec_device="cuda")
input_text = "Monday, (laugh) there's gonna be haze, but Tuesday, look for thunderstorms."

ref_text = "samples/sign.txt"
ref_audio_path = "samples/sign.wav"

ref_text = open(ref_text, "r").read().strip()
ref_codes = tts.encode_reference(ref_audio_path)

start_time = time.time()
wav = tts.infer(input_text, ref_codes, ref_text)
end_time = time.time()

sf.write("output.wav", wav, 24000)

duration = end_time - start_time
num_samples = len(wav)
audio_duration = num_samples / 24000  # seconds, since sample rate is 24000 Hz
rtf = duration / audio_duration if audio_duration > 0 else 0
print(f"Real-Time Factor (RTF): {rtf:.3f}, total time: {duration:.2f} sec, audio duration: {audio_duration:.2f} sec")