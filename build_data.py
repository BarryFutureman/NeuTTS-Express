import os
import argparse
import shutil
import zipfile
import json
import glob
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import torch
from torchaudio import transforms as T
import soundfile as sf
import pandas as pd
from huggingface_hub import hf_hub_download, login, HfApi

from neucodec import NeuCodec

TARGET_SR = 16_000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = None

SPLIT_FILES = {
    "train": "train.jsonl",
    "validation": "val.jsonl",
    "test": "test.jsonl",
}

EMOTIONS = ["angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised"]
CACHE_DIR = "./cache"
TEMP_EXTRACT_DIR = "./temp_audio_extraction"

def setup_model(cache_dir="./cache"):
    global MODEL
    if MODEL is not None:
        return MODEL
    print(f"Loading NeuCodec model to {DEVICE}...")
    model = NeuCodec.from_pretrained("neuphonic/neucodec", cache_dir=cache_dir)
    model.eval().to(DEVICE)
    MODEL = model
    return model

def load_metadata_index(cache_dir):
    """Download and parse JSONL files."""
    print("Pre-loading metadata from JSONL files...")
    meta_index = {} 
    
    for split_name, filename in SPLIT_FILES.items():
        print(f"Downloading {filename} for split '{split_name}'...")
        try:
            local_path = hf_hub_download(
                repo_id="yhaha/EmoVoice-DB", 
                filename=filename,
                repo_type="dataset",
                cache_dir=cache_dir
            )
        except Exception as e:
            print(f"[ERROR] Failed to download {filename}: {e}")
            continue
        
        with open(local_path, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                wav_rel_path = data.get("target_wav")
                if wav_rel_path:
                    meta_index[wav_rel_path] = {
                        "data": data,
                        "split": split_name
                    }
    print(f"Metadata loaded. Total samples: {len(meta_index)}")
    return meta_index

def preprocess_audio_file(args_tuple):
    """Preprocess a single audio file (for multiprocessing)"""
    wav_path, matched_key, meta_entry = args_tuple
    
    try:
        # Read Audio
        wav, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        y = torch.tensor(wav, dtype=torch.float32)

        # Preprocessing
        if y.ndim == 1:
            y = y.unsqueeze(0)
        elif y.ndim == 2:
            y = y.mean(dim=0, keepdim=True)

        if sr != TARGET_SR:
            resampler = T.Resample(orig_freq=sr, new_freq=TARGET_SR)
            y = resampler(y)

        # Construct metadata
        original_data = meta_entry["data"]
        emotion = original_data.get("emotion", "neutral")
        source_text = original_data.get("source_text", "")
        key = original_data.get("key", "")
        speaker = key.split("_")[-1] if (key and "_" in key) else "default"
        
        return {
            "audio_tensor": y.squeeze(0).numpy(),  # Convert to numpy for pickling
            "id": key if key else os.path.basename(wav_path),
            "text": source_text,
            "style": emotion,
            "speaker": speaker,
            "split": meta_entry["split"]
        }

    except Exception as e:
        print(f"[WARN] Failed to preprocess {wav_path}: {e}")
        return None

def encode_single_audio(item, model, device):
    """Encode a single preprocessed audio"""
    try:
        # Convert numpy back to tensor: (T,) -> (1, 1, T)
        y = torch.from_numpy(item["audio_tensor"]).unsqueeze(0).unsqueeze(0)
        
        # Encode with NeuCodec
        with torch.no_grad():
            fsq_codes = model.encode_code(y)
        
        # Convert codes to list
        codes_list = fsq_codes.flatten().detach().cpu().numpy().astype(np.int32).tolist()
        
        return {
            "id": item["id"],
            "text": f"({item['style']}) {item['text']}",
            "codes": codes_list,
            "style": item["style"],
            "speaker": item["speaker"],
            "split": item["split"]
        }
    except Exception as e:
        import traceback
        print(f"\n{'='*60}")
        print(f"[ERROR] Failed to encode: {item.get('id', 'unknown')}")
        print(f"Error type: {type(e).__name__}")
        print(f"Error message: {e}")
        print(f"Full traceback:\n{traceback.format_exc()}")
        print(f"{'='*60}\n")
        return None

def flush_buffer_to_hub(buffer, shard_counters, api, repo_id):
    """Upload buffered data to HuggingFace Hub"""
    for split_name, rows in buffer.items():
        if not rows:
            continue
            
        df = pd.DataFrame(rows)
        save_df = df.drop(columns=["split"])
        
        shard_idx = shard_counters[split_name]
        filename = f"{split_name}-{shard_idx:05d}.parquet"
        local_parquet_path = os.path.join(TEMP_EXTRACT_DIR, filename)
        
        save_df.to_parquet(local_parquet_path, compression='snappy')
        
        print(f"Uploading {filename} ({len(rows)} samples) to data/{split_name}/...")
        try:
            api.upload_file(
                path_or_fileobj=local_parquet_path,
                path_in_repo=f"data/{split_name}/{filename}",
                repo_id=repo_id,
                repo_type="dataset"
            )
        except Exception as e:
            print(f"[ERROR] Upload failed for {filename}: {e}")
            
        os.remove(local_parquet_path)
        shard_counters[split_name] += 1
    
    for split_name in buffer.keys():
        buffer[split_name] = []

def process_emotion_batch(emotion, meta_index, model, device, args, api, buffer, shard_counters):
    """Process all files for one emotion with pipeline parallelism"""
    
    # Download Zip
    print(f"Downloading audio/{emotion}.zip...")
    try:
        zip_path = hf_hub_download(
            repo_id="yhaha/EmoVoice-DB",
            filename=f"audio/{emotion}.zip",
            repo_type="dataset",
            cache_dir=args.cache_dir
        )
    except Exception as e:
        print(f"[ERROR] Could not download {emotion}.zip: {e}")
        return

    # Extract Zip
    print(f"Extracting {emotion}.zip...")
    extract_path = os.path.join(TEMP_EXTRACT_DIR, emotion)
    if os.path.exists(extract_path):
        shutil.rmtree(extract_path)
    os.makedirs(extract_path, exist_ok=True)
    
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(extract_path)
        
    # Collect WAV files with metadata
    wav_files = glob.glob(f"{extract_path}/**/*.wav", recursive=True)
    print(f"Found {len(wav_files)} audio files for {emotion}")
    
    # Prepare tasks for preprocessing
    tasks = []
    for wav_path in wav_files:
        rel_path = os.path.relpath(wav_path, extract_path)
        
        # Key matching logic
        matched_key = None
        if rel_path in meta_index:
            matched_key = rel_path
        elif f"audio/{emotion}/{os.path.basename(wav_path)}" in meta_index:
            matched_key = f"audio/{emotion}/{os.path.basename(wav_path)}"
        
        if matched_key:
            tasks.append((wav_path, matched_key, meta_index[matched_key]))
    
    print(f"Processing {len(tasks)} matched files with pipeline parallelism...")
    
    processed_count = 0
    
    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        # Submit all preprocessing tasks
        future_to_task = {executor.submit(preprocess_audio_file, task): task for task in tasks}
        
        for future in as_completed(future_to_task):
            preprocessed = future.result()
            if preprocessed is None:
                continue
            
            result_row = encode_single_audio(preprocessed, model, device)
            
            if result_row:
                split = result_row["split"]
                buffer[split].append(result_row)
                processed_count += 1
                
                # Progress update every 100 samples
                if processed_count % 100 == 0:
                    print(f"Processed {processed_count}/{len(tasks)} samples...")
                
                # Flush buffer if needed
                if len(buffer[split]) >= args.shard_size:
                    partial_buffer = {split: buffer[split]}
                    flush_buffer_to_hub(partial_buffer, shard_counters, api, args.repo_id)
                    buffer[split] = []
            
            # Clear GPU cache periodically
            if processed_count % 500 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    # Cleanup extracted files immediately after processing
    print(f"Cleaning up extracted files for {emotion}...")
    shutil.rmtree(extract_path)
    
    # Clear GPU cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    print(f"Completed {emotion}: processed {processed_count} samples")

def main():
    parser = argparse.ArgumentParser(description="Process EmoVoice-DB with optimized pipeline.")
    parser.add_argument("--repo-id", default="cheryltian/emovoice-neucodec")
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--cache-dir", default="./cache")
    parser.add_argument("--shard-size", type=int, default=2000)
    parser.add_argument("--num-workers", type=int, default=4, help="Number of workers for audio preprocessing")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    token = args.hf_token or os.getenv("HUGGINGFACE_TOKEN")
    if token:
        login(token=token)
    
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=args.private, exist_ok=True)

    model = setup_model(args.cache_dir)
    
    # Load metadata
    meta_index = load_metadata_index(args.cache_dir)
    
    buffer = defaultdict(list) 
    shard_counters = defaultdict(int)
    
    os.makedirs(TEMP_EXTRACT_DIR, exist_ok=True)

    for emotion in EMOTIONS:
        print(f"\n{'='*60}")
        print(f"Processing emotion: {emotion}")
        print(f"{'='*60}")
        
        process_emotion_batch(
            emotion, 
            meta_index, 
            model, 
            DEVICE, 
            args, 
            api, 
            buffer, 
            shard_counters
        )

    # Final Flush
    print("\n" + "="*60)
    print("Processing complete. Uploading remaining buffer...")
    print("="*60)
    flush_buffer_to_hub(buffer, shard_counters, api, args.repo_id)
    
    if os.path.exists(TEMP_EXTRACT_DIR):
        shutil.rmtree(TEMP_EXTRACT_DIR)
        
    print("\nAll done!")

if __name__ == "__main__":
    main()