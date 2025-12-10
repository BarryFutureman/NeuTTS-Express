import os
import argparse
from typing import Dict, Any
import io
import tempfile
import time
import librosa

import numpy as np
import torch
from torchaudio import transforms as T
from datasets import load_dataset, DatasetDict, Audio, Dataset
import soundfile as sf
from tqdm import tqdm  # Add tqdm for progress tracking

from neucodec import NeuCodec
from snac import SNAC  # Import SNAC for comparison
from nano_codec import NanoCoder  # Added NanoCoder import

TARGET_SR = 16_000
SNAC_SR = 24_000
NANO_SR = 22_050  # Nano codec expected sample rate
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = None
SNAC_MODEL = None  # Global variable for SNAC model
NANO_MODEL = None  # Global variable for NanoCoder


def setup_model() -> NeuCodec:
    model = NeuCodec.from_pretrained("neuphonic/neucodec", cache_dir="./cache")
    model.eval().to(DEVICE)
    return model


def setup_snac_model() -> SNAC:
    """Set up the SNAC model."""
    model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz", cache_dir="./cache")
    model.eval().to(DEVICE)
    return model


def setup_nano_model():
    """Set up the NanoCoder model if CUDA is available. NanoCoder requires CUDA."""
    if not torch.cuda.is_available():
        print("CUDA not available — skipping Nano codec evaluation.")
        return None
    # instantiate with device index 0 (adjust if multiple GPUs required)
    model = NanoCoder(device_ranc=0, sample_rate=NANO_SR)
    return model


# new: helpers to compute and format model sizes
def _model_param_bytes(model):
    if model is None:
        return 0
    # unwrap NanoCoder to its internal nemo model
    if isinstance(model, NanoCoder):
        m = model.nemo_codec_model
    else:
        m = model
    try:
        total = 0
        for p in m.parameters():
            total += p.numel() * p.element_size()
        return total
    except Exception:
        # fallback to state_dict if parameters() not available
        try:
            total = 0
            for v in m.state_dict().values():
                total += v.numel() * v.element_size()
            return total
        except Exception:
            return 0


def _format_size(nbytes: int) -> str:
    if nbytes == 0:
        return "0 B"
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if nbytes < 1024.0:
            return f"{nbytes:.2f} {unit}"
        nbytes /= 1024.0
    return f"{nbytes:.2f} PB"


def calculate_snr(original, reconstructed):
    """Higher is better (in dB)."""
    noise = original - reconstructed
    snr = 10 * np.log10(np.sum(original**2) / (np.sum(noise**2) + 1e-10))
    return snr


def evaluate_example(audio):
    """Evaluate a single audio example."""
    if not isinstance(audio, dict) or "bytes" not in audio or audio["bytes"] is None:
        raise RuntimeError(f"Audio bytes not available. Got: {audio}")

    # Decode from bytes using soundfile
    wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
    # Ensure mono
    if wav.ndim == 2:
        wav = wav.mean(axis=1)

    # Resample original to model SR (numpy)
    if sr != TARGET_SR:
        wav_res = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
    else:
        wav_res = wav.astype(np.float32)

    # Build torch tensor from the resampled numpy audio and move to device
    y = torch.tensor(wav_res, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)

    # Encode and decode
    with torch.no_grad():
        start_encode = time.time()
        codes = MODEL.encode_code(y.cpu())  # Move tensor to CPU before passing to NeuCodec
        encode_time = time.time() - start_encode

        start_decode = time.time()
        reconstructed = MODEL.decode_code(codes)
        decode_time = time.time() - start_decode

    # Count tokens
    num_tokens = len(codes.flatten().cpu().numpy())

    # Convert back to numpy and trim to same length
    recon_np = reconstructed.squeeze().cpu().numpy()
    min_len = min(len(wav_res), len(recon_np))
    wav_trim = wav_res[:min_len]
    recon_trim = recon_np[:min_len]

    # Calculate SNR
    snr = calculate_snr(wav_trim, recon_trim)

    return snr, encode_time, decode_time, num_tokens


def evaluate_snac(audio):
    """Evaluate a single audio example using SNAC."""
    if not isinstance(audio, dict) or "bytes" not in audio or audio["bytes"] is None:
        raise RuntimeError(f"Audio bytes not available. Got: {audio}")

    # Decode from bytes using soundfile
    wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
    # Ensure mono
    if wav.ndim == 2:
        wav = wav.mean(axis=1)

    # Resample original to SNAC SR (numpy)
    if sr != SNAC_SR:
        wav_res = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=SNAC_SR)
    else:
        wav_res = wav.astype(np.float32)

    # Build tensor on device
    y = torch.tensor(wav_res, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)

    # Encode and decode with SNAC
    with torch.no_grad():
        start_encode = time.time()
        codes = SNAC_MODEL.encode(y)
        encode_time = time.time() - start_encode

        start_decode = time.time()
        reconstructed = SNAC_MODEL.decode(codes)
        decode_time = time.time() - start_decode

    # Count tokens
    num_tokens = sum(len(c.flatten()) for c in codes)

    # Convert back to numpy and trim to same length
    recon_np = reconstructed.squeeze().cpu().numpy()
    min_len = min(len(wav_res), len(recon_np))
    wav_trim = wav_res[:min_len]
    recon_trim = recon_np[:min_len]

    # Calculate SNR
    snr = calculate_snr(wav_trim, recon_trim)

    return snr, encode_time, decode_time, num_tokens


def evaluate_nano(audio):
    """Evaluate a single audio example using the Nano codec."""
    if NANO_MODEL is None:
        raise RuntimeError("NANO_MODEL is not initialized.")

    if not isinstance(audio, dict) or "bytes" not in audio or audio["bytes"] is None:
        raise RuntimeError(f"Audio bytes not available. Got: {audio}")

    # Decode from bytes using soundfile
    wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
    # Ensure mono
    if wav.ndim == 2:
        wav = wav.mean(axis=1)

    # Resample original to Nano SR (numpy)
    if sr != NANO_SR:
        wav_res = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=NANO_SR)
    else:
        wav_res = wav.astype(np.float32)

    # Encode and decode with NanoCoder (times measured)
    start_encode = time.time()
    encoded = NANO_MODEL(wav_res, sr=NANO_SR)
    encode_time = time.time() - start_encode

    start_decode = time.time()
    reconstructed = NANO_MODEL.decode(encoded, target_sr=NANO_SR)
    decode_time = time.time() - start_decode

    # Count tokens (sum of lengths of the 4 nano layers)
    num_tokens = sum(len(encoded[f"nano_layer_{i}"]) for i in range(1, 5))

    # Convert back to numpy and trim to same length
    recon_np = reconstructed.squeeze() if reconstructed.ndim > 0 else reconstructed
    min_len = min(len(wav_res), len(recon_np))
    wav_trim = wav_res[:min_len]
    recon_trim = recon_np[:min_len]

    # Calculate SNR
    snr = calculate_snr(wav_trim, recon_trim)

    return snr, encode_time, decode_time, num_tokens


def process_split(ds_split, max_samples=None):
    total_rows = 112_160  # Hard-coded total number of rows for tqdm

    if max_samples is not None:
        ds_split = ds_split.take(max_samples)

    # decode=False prevents torchcodec crash
    ds_split = ds_split.cast_column("audio", Audio(decode=False))

    neu_snr_values, neu_encode_times, neu_decode_times, neu_token_counts = [], [], [], []
    snac_snr_values, snac_encode_times, snac_decode_times, snac_token_counts = [], [], [], []

    # Prepare Nano lists only if model exists
    nano_enabled = NANO_MODEL is not None
    if nano_enabled:
        nano_snr_values, nano_encode_times, nano_decode_times, nano_token_counts = [], [], [], []

    # Evaluate each example
    for example in tqdm(ds_split, total=min(max_samples or total_rows, total_rows), desc="Evaluating examples"):
        # Evaluate NeuCodec
        neu_snr, neu_encode_time, neu_decode_time, neu_tokens = evaluate_example(example["audio"])
        neu_snr_values.append(neu_snr)
        neu_encode_times.append(neu_encode_time)
        neu_decode_times.append(neu_decode_time)
        neu_token_counts.append(neu_tokens)

        # Evaluate SNAC
        snac_snr, snac_encode_time, snac_decode_time, snac_tokens = evaluate_snac(example["audio"])
        snac_snr_values.append(snac_snr)
        snac_encode_times.append(snac_encode_time)
        snac_decode_times.append(snac_decode_time)
        snac_token_counts.append(snac_tokens)

        # Evaluate Nano if available
        if nano_enabled:
            nano_snr, nano_encode_time, nano_decode_time, nano_tokens = evaluate_nano(example["audio"])
            nano_snr_values.append(nano_snr)
            nano_encode_times.append(nano_encode_time)
            nano_decode_times.append(nano_decode_time)
            nano_token_counts.append(nano_tokens)

    # Calculate and print averages for NeuCodec
    avg_neu_snr = np.mean(neu_snr_values)
    avg_neu_encode_time = np.mean(neu_encode_times)
    avg_neu_decode_time = np.mean(neu_decode_times)
    avg_neu_tokens = np.mean(neu_token_counts)

    print(f"NeuCodec - Average SNR: {avg_neu_snr:.2f} dB")
    print(f"NeuCodec - Average Encode Time: {avg_neu_encode_time:.4f} seconds")
    print(f"NeuCodec - Average Decode Time: {avg_neu_decode_time:.4f} seconds")
    print(f"NeuCodec - Average Tokens: {avg_neu_tokens:.2f}")

    # Calculate and print averages for SNAC
    avg_snac_snr = np.mean(snac_snr_values)
    avg_snac_encode_time = np.mean(snac_encode_times)
    avg_snac_decode_time = np.mean(snac_decode_times)
    avg_snac_tokens = np.mean(snac_token_counts)

    print(f"SNAC - Average SNR: {avg_snac_snr:.2f} dB")
    print(f"SNAC - Average Encode Time: {avg_snac_encode_time:.4f} seconds")
    print(f"SNAC - Average Decode Time: {avg_snac_decode_time:.4f} seconds")
    print(f"SNAC - Average Tokens: {avg_snac_tokens:.2f}")

    # Print Nano averages if enabled
    if nano_enabled:
        avg_nano_snr = np.mean(nano_snr_values)
        avg_nano_encode_time = np.mean(nano_encode_times)
        avg_nano_decode_time = np.mean(nano_decode_times)
        avg_nano_tokens = np.mean(nano_token_counts)

        print(f"NanoCodec - Average SNR: {avg_nano_snr:.2f} dB")
        print(f"NanoCodec - Average Encode Time: {avg_nano_encode_time:.4f} seconds")
        print(f"NanoCodec - Average Decode Time: {avg_nano_decode_time:.4f} seconds")
        print(f"NanoCodec - Average Tokens: {avg_nano_tokens:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate NeuCodec and SNAC reconstruction quality.")
    parser.add_argument("--source-repo", default="BarryFutureman/tts-generated-audio")
    parser.add_argument("--source-split", default="train", help="Split to process from the source dataset.")
    parser.add_argument("--max-samples", type=int, default=100, help="Limit number of samples per split.")
    parser.add_argument("--cache-dir", default="./cache", help="HF datasets cache dir.")
    parser.add_argument("--tmp-dir", default="/dev/shm", help="Temporary directory for intermediate files.")
    args = parser.parse_args()

    # Set temporary directory to /dev/shm to avoid disk quota issues
    os.environ["TMPDIR"] = args.tmp_dir
    os.environ["TEMP"] = args.tmp_dir
    os.environ["TMP"] = args.tmp_dir
    tempfile.tempdir = args.tmp_dir
    
    # Ensure the tmp directory exists
    os.makedirs(args.tmp_dir, exist_ok=True)

    global MODEL, SNAC_MODEL, NANO_MODEL
    MODEL = setup_model()
    SNAC_MODEL = setup_snac_model()
    NANO_MODEL = setup_nano_model()

    # Print model sizes
    neu_bytes = _model_param_bytes(MODEL)
    snac_bytes = _model_param_bytes(SNAC_MODEL)
    nano_bytes = _model_param_bytes(NANO_MODEL)

    print(f"NeuCodec size: {_format_size(neu_bytes)}")
    print(f"SNAC size: {_format_size(snac_bytes)}")
    if NANO_MODEL is not None:
        print(f"NanoCodec size: {_format_size(nano_bytes)}")
    else:
        print("NanoCodec size: (skipped)")

    print(f"Loading split '{args.source_split}' from '{args.source_repo}' (streaming)...")
    split = load_dataset(args.source_repo, split=args.source_split, streaming=True)
    process_split(split, max_samples=args.max_samples)

    print(f"Using device: {DEVICE}")
    print("Evaluation complete.")


if __name__ == "__main__":
    main()

