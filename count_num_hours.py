from datasets import load_dataset

def calculate_total_audio_hours():
    # Load the dataset to get all available splits
    dataset_splits = load_dataset("BarryFutureman/maya-distill-data", cache_dir="/dev/shm/datasets")

    total_duration = 0

    # Loop through all splits and calculate total duration
    for split_name, split_data in dataset_splits.items():
        print(f"Processing split: {split_name}")
        for sample in split_data:
            # Decode audio to get duration
            audio = sample["audio"]
            total_duration += audio["array"].shape[0] / audio["sampling_rate"]

    # Convert to hours
    total_hours = total_duration / 3600

    print(f"Total audio duration: {total_hours:.2f} hours")

if __name__ == "__main__":
    calculate_total_audio_hours()
