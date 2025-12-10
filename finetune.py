import warnings
import re
import os
import torch
import torch.nn.functional as F
import phonemizer
from phonemizer.logger import get_logger
import logging
import random
from torch.utils.data import Dataset, DataLoader

import argparse
from functools import partial
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from datasets import load_dataset, concatenate_datasets, Features, Value, Sequence
import wandb
from peft import get_peft_model, LoraConfig, TaskType

# Initialize standard logging to replace loguru
logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)
# Hard-disable phonemizer logger: set CRITICAL, stop propagation, attach NullHandler
phon_logger = logging.getLogger("phonemizer")
phon_logger.setLevel(logging.CRITICAL)
phon_logger.propagate = False
phon_logger.handlers = [logging.NullHandler()]
# Suppress warnings emitted via the warnings module from phonemizer
warnings.filterwarnings("ignore", module="phonemizer")


ACRONYM = re.compile(r"(?:[a-zA-Z]\.){2,}")
ACRONYM_NO_PERIOD = re.compile(r"(?:[A-Z]){2,}")


def data_filter(sample):
    text = sample["text"]

    if len(text) == 0:
        return False

    if re.search(r'\d', text):
        return False

    if '£' in text or '$' in text:
        return False

    return True


class TTSDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


class DataCollator:
    def __init__(self, tokenizer, max_len, dataset, k=4):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.k = k
        self.g2p = phonemizer.backend.EspeakBackend(
            language='en-us',
            preserve_punctuation=True,
            with_stress=True,
            logger=get_logger(verbosity='quiet')
        )
        
        # Cache special token ids
        self.speech_gen_start = tokenizer.convert_tokens_to_ids('<|SPEECH_GENERATION_START|>')
        self.speech_gen_end = tokenizer.convert_tokens_to_ids('<|SPEECH_GENERATION_END|>')
        self.mask_token_ids = [tokenizer.convert_tokens_to_ids(f'<mask_{i+1}>') for i in range(k)]
        self.ignore_index = -100
        
        # Build speaker index for finding same-speaker samples (only for samples with valid speaker)
        self.speaker_to_indices = {}
        for idx, sample in enumerate(dataset):
            speaker = sample.get("speaker")
            if speaker is not None:  # Skip None speakers
                if speaker not in self.speaker_to_indices:
                    self.speaker_to_indices[speaker] = []
                self.speaker_to_indices[speaker].append(idx)
        
        self.dataset = dataset

    def get_same_speaker_sample(self, speaker, exclude_idx=None):
        """Get a random sample from the same speaker."""
        indices = self.speaker_to_indices.get(speaker, [])
        if exclude_idx is not None:
            indices = [i for i in indices if i != exclude_idx]
        if not indices:
            return None
        idx = random.choice(indices)
        return self.dataset[idx]

    def phonemize_text(self, text):
        """Phonemize text with preserved parenthetical content."""
        text = text.replace('<', '(').replace('>', ')')
        
        # Find all parenthesized content
        pattern = r'\([^)]*\)'
        preserved_matches = list(re.finditer(pattern, text))
        
        if not preserved_matches:
            # No parentheses, just phonemize directly
            phones = self.g2p.phonemize([text])
            if not phones or not phones[0]:
                return None
            phones = " ".join(phones[0].split())
            return phones
        
        # Split text by parenthesized content
        parts = re.split(pattern, text)
        preserved_texts = [m.group() for m in preserved_matches]
        
        # Phonemize only the non-parenthesized parts
        phonemized_parts = []
        for part in parts:
            if part.strip():
                phonemized = self.g2p.phonemize([part])
                if not phonemized or not phonemized[0]:
                    phonemized_parts.append("")
                else:
                    phonemized_parts.append(" ".join(phonemized[0].split()))
            else:
                phonemized_parts.append("")
        
        # Interleave phonemized parts with preserved texts
        result = []
        for i, phonemized_part in enumerate(phonemized_parts):
            if phonemized_part:
                result.append(phonemized_part)
            if i < len(preserved_texts):
                result.append(preserved_texts[i])
        
        return " ".join(result)

    def preprocess_single(self, sample):
        """Process a single sample without reference audio."""
        codes = sample["codes"]
        text = sample["text"]
        
        # Phonemize text
        phones = self.phonemize_text(text)
        if phones is None:
            return None
        
        codes_str = "".join([f"<|speech_{i}|>" for i in codes])
        
        # Build chat prompt without reference
        chat = (
            f"user: Convert the text to speech:"
            f"<|TEXT_PROMPT_START|>{phones}<|TEXT_PROMPT_END|>\n"
            f"assistant:<|SPEECH_GENERATION_START|>{codes_str}<|SPEECH_GENERATION_END|>"
        )
        
        ids = self.tokenizer.encode(chat)
        input_ids = torch.tensor(ids, dtype=torch.long)
        labels = torch.full_like(input_ids, self.ignore_index)
        
        # Compute loss on all speech tokens
        speech_gen_start_idx = (input_ids == self.speech_gen_start).nonzero(as_tuple=True)[0]
        if len(speech_gen_start_idx) > 0:
            speech_gen_start_idx = speech_gen_start_idx[0].item()
            labels[speech_gen_start_idx:] = input_ids[speech_gen_start_idx:]
        
        return input_ids, labels

    def preprocess_paired(self, ref_sample, target_sample):
        """Process two samples from the same speaker, masking loss on ref audio."""
        ref_codes = ref_sample["codes"]
        ref_text = ref_sample["text"]
        target_codes = target_sample["codes"]
        target_text = target_sample["text"]
        
        # Phonemize both texts
        ref_phones = self.phonemize_text(ref_text)
        target_phones = self.phonemize_text(target_text)
        
        if ref_phones is None or target_phones is None:
            return None
        
        ref_codes_str = "".join([f"<|speech_{i}|>" for i in ref_codes])
        target_codes_str = "".join([f"<|speech_{i}|>" for i in target_codes])
        
        # Build chat prompt matching inference format:
        # Text prompt combines ref_phones + target_phones
        # Speech section: ref_codes followed by target_codes (no separate SPEECH_PROMPT tags)
        chat = (
            f"user: Convert the text to speech:"
            f"<|TEXT_PROMPT_START|>{ref_phones} {target_phones}<|TEXT_PROMPT_END|>\n"
            f"assistant:<|SPEECH_GENERATION_START|>{ref_codes_str}{target_codes_str}<|SPEECH_GENERATION_END|>"
        )
        
        ids = self.tokenizer.encode(chat)
        input_ids = torch.tensor(ids, dtype=torch.long)
        labels = torch.full_like(input_ids, self.ignore_index)
        
        # Only compute loss on the target speech generation part
        # We want to train the model to predict target codes after seeing ref codes
        # Layout: ... <|SPEECH_GENERATION_START|> [ref_codes] [target_codes] <|SPEECH_GENERATION_END|>
        # Position:   speech_gen_start_idx       +1...+len(ref) +len(ref)+1...
        # 
        # For autoregressive: input[i] predicts label[i+1]
        # We want loss on predicting target_codes[0] given ref_codes[-1], so:
        speech_gen_start_idx = (input_ids == self.speech_gen_start).nonzero(as_tuple=True)[0]
        if len(speech_gen_start_idx) > 0:
            speech_gen_start_idx = speech_gen_start_idx[0].item()
            # Start computing loss from the position that predicts the first target code
            # Input at (speech_gen_start_idx + len(ref_codes)) predicts label at same position (after shift)
            target_start_idx = speech_gen_start_idx + len(ref_codes)
            labels[target_start_idx:] = input_ids[target_start_idx:]
        
        return input_ids, labels

    def __call__(self, batch):
        processed_batch = []
        
        for sample_idx, sample in enumerate(batch):
            try:
                # Only do pairing if sample has a valid (non-None) speaker
                speaker = sample.get("speaker")
                if speaker is not None:
                    # Find another sample with the same speaker to use as reference
                    ref_sample = self.get_same_speaker_sample(speaker, exclude_idx=None)
                    if ref_sample is None:
                        # No other sample from same speaker, use single mode
                        result = self.preprocess_single(sample)
                    else:
                        result = self.preprocess_paired(ref_sample, sample)
                else:
                    # No valid speaker info: use single-sample mode (no reference audio)
                    result = self.preprocess_single(sample)
                
                if result is None:
                    continue
                full_ids, full_labels = result
                
                # Standard NTP when k=0
                if self.k == 0:
                    input_ids = full_ids[:-1]
                    labels = full_labels[1:]
                    mtp_mask = torch.zeros(len(labels), dtype=torch.long)
                    
                    # Truncate if exceeds max_len
                    if len(input_ids) > self.max_len:
                        input_ids = input_ids[:self.max_len]
                        labels = labels[:self.max_len]
                        mtp_mask = mtp_mask[:self.max_len]
                    
                    processed_batch.append({
                        "input_ids": input_ids,
                        "labels": labels,
                        "mtp_mask": mtp_mask
                    })
                    continue
                # =================================
                
                # MTP Augmentation (when k > 0)
                seq_len = len(full_ids)
                if seq_len <= self.k + 1:
                    continue
                
                # Find index after <|SPEECH_GENERATION_START|>
                speech_gen_start_idx = (full_ids == self.speech_gen_start).nonzero(as_tuple=True)[0]
                if len(speech_gen_start_idx) == 0:
                    continue
                min_split = speech_gen_start_idx[0] + 1

                # Pick random split point i such that we have at least k tokens after it
                max_split = seq_len - self.k - 1
                if max_split < min_split:
                    continue

                split_idx = random.randint(min_split, max_split)
                
                prefix = full_ids[:split_idx]
                masks = torch.tensor(self.mask_token_ids, dtype=torch.long)
                input_ids = torch.cat([prefix, masks])
                
                ntp_labels = full_labels[1 : split_idx + 1]
                mtp_labels = full_ids[split_idx + 1 : split_idx + 1 + self.k]
                
                labels = torch.cat([ntp_labels, mtp_labels])
                
                # MTP Mask (0 for NTP, 1 for MTP)
                mtp_mask = torch.cat([
                    torch.zeros(len(ntp_labels), dtype=torch.long),
                    torch.ones(len(mtp_labels), dtype=torch.long)
                ])
                
                # Truncate if exceeds max_len
                if len(input_ids) > self.max_len:
                    input_ids = input_ids[:self.max_len]
                    labels = labels[:self.max_len]
                    mtp_mask = mtp_mask[:self.max_len]
                
                processed_batch.append({
                    "input_ids": input_ids,
                    "labels": labels,
                    "mtp_mask": mtp_mask
                })
                
            except Exception as e:
                LOGGER.warning(f"Error processing sample: {e}")
                continue
        
        if not processed_batch:
            # Fallback if batch is empty (should handle gracefully or retry, but for now return empty dict which might crash trainer)
            # Better to return a dummy batch or raise error
            return {}

        # Padding
        input_ids = [f["input_ids"] for f in processed_batch]
        labels = [f["labels"] for f in processed_batch]
        mtp_mask = [f["mtp_mask"] for f in processed_batch]
        attention_mask = [torch.ones_like(ids) for ids in input_ids]

        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=self.ignore_index)
        mtp_mask = torch.nn.utils.rnn.pad_sequence(mtp_mask, batch_first=True, padding_value=0) # Pad with 0 (NTP) or ignore? 0 is safe as labels are -100
        attention_mask = torch.nn.utils.rnn.pad_sequence(attention_mask, batch_first=True, padding_value=0)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "mtp_mask": mtp_mask
        }


class MyTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # Extract mtp_mask and remove from inputs so model doesn't complain
        mtp_mask = inputs.pop("mtp_mask", None)
        # Remove labels so model doesn't compute standard loss (which shifts labels incorrectly for our aligned data)
        labels = inputs.pop("labels", None)
        
        # Forward pass
        outputs = model(**inputs)
        logits = outputs.logits
        
        # Compute custom loss
        if mtp_mask is not None and labels is not None:
            # Flatten
            logits = logits.view(-1, logits.size(-1))
            labels = labels.view(-1)
            mtp_mask = mtp_mask.view(-1)
            
            # Calculate CrossEntropy for all
            # reduction='none' to separate NTP and MTP
            loss_all = F.cross_entropy(logits, labels, reduction='none', ignore_index=-100)
            
            # Mask out NTP and MTP parts
            # mtp_mask is 1 for MTP, 0 for NTP
            
            loss_ntp = (loss_all * (1 - mtp_mask)).sum() / ((1 - mtp_mask).sum() + 1e-8)
            loss_mtp = (loss_all * mtp_mask).sum() / (mtp_mask.sum() + 1e-8)
            
            # Total loss with coefficient (e.g., 1.0)
            lambda_mtp = 1.0
            total_loss = loss_ntp + lambda_mtp * loss_mtp

            # # Log losses to wandb
            # wandb.log({
            #     "loss_ntp": loss_ntp.item(),
            #     "loss_mtp": loss_mtp.item(),
            #     "total_loss": total_loss.item()
            # })

        else:
            raise NotImplementedError("MTP mask or labels missing in inputs.")

        return (total_loss, outputs) if return_outputs else total_loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """Custom evaluation function computing NTP and MTP losses separately."""
        eval_dataloader = self.get_eval_dataloader(eval_dataset)
        model = self.model
        model.eval()
        
        total_loss = 0.0
        total_ntp_loss = 0.0
        total_mtp_loss = 0.0
        num_batches = 0
        
        for batch in eval_dataloader:
            batch = {k: v.to(model.device) for k, v in batch.items()}
            mtp_mask = batch.pop("mtp_mask", None)
            labels = batch.pop("labels", None)
            
            with torch.no_grad():
                outputs = model(**batch)
                logits = outputs.logits
                
                if mtp_mask is not None and labels is not None:
                    logits_flat = logits.view(-1, logits.size(-1))
                    labels_flat = labels.view(-1)
                    mtp_mask_flat = mtp_mask.view(-1)
                    
                    loss_all = F.cross_entropy(logits_flat, labels_flat, reduction='none', ignore_index=-100)
                    
                    ntp_count = (1 - mtp_mask_flat).sum()
                    mtp_count = mtp_mask_flat.sum()
                    
                    loss_ntp = (loss_all * (1 - mtp_mask_flat)).sum() / (ntp_count + 1e-8)
                    loss_mtp = (loss_all * mtp_mask_flat).sum() / (mtp_count + 1e-8)
                    
                    lambda_mtp = 1.0
                    batch_loss = loss_ntp + lambda_mtp * loss_mtp
                    
                    total_loss += batch_loss.item()
                    total_ntp_loss += loss_ntp.item()
                    total_mtp_loss += loss_mtp.item()
                    num_batches += 1
        
        model.train()
        
        if num_batches == 0:
            return {f"{metric_key_prefix}_loss": 0.0}
        
        metrics = {
            f"{metric_key_prefix}_loss": total_loss / num_batches,
            f"{metric_key_prefix}_ntp_loss": total_ntp_loss / num_batches,
            f"{metric_key_prefix}_mtp_loss": total_mtp_loss / num_batches,
        }
        
        self.log(metrics)
        return metrics

    def get_eval_dataloader(self, eval_dataset=None) -> DataLoader:
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        collator = getattr(self, 'eval_data_collator', self.data_collator)
        return DataLoader(
            eval_dataset,
            batch_size=self.args.per_device_eval_batch_size,
            shuffle=False,
            num_workers=self.args.dataloader_num_workers,
            collate_fn=collator,
            pin_memory=True,
            drop_last=False,
        )

    def get_train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            shuffle=True,
            num_workers=self.args.dataloader_num_workers,
            collate_fn=self.data_collator,
            pin_memory=True,
            drop_last=self.args.dataloader_drop_last,
            prefetch_factor=4,
            persistent_workers=True,
        )


def main():
    parser = argparse.ArgumentParser(description="Finetune NeuTTS model")
    parser.add_argument("--restore_from", type=str, default="output/neutts-express")
    parser.add_argument("--save_root", type=str, default="./output")
    parser.add_argument("--run_name", type=str, default="neutts-finetune")
    parser.add_argument("--codebook_size", type=int, default=65536)
    parser.add_argument("--max_seq_len", type=int, default=768)
    parser.add_argument("--lr", type=float, default=0.00004)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--warmup_ratio", type=float, default=0.00)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--logging_steps", type=int, default=4)
    parser.add_argument("--save_steps", type=int, default=999999)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--num_epochs", type=int, default=6)
    parser.add_argument("--mtp_k", type=int, default=0, help="Number of mask tokens for MTP")
    args = parser.parse_args()

    checkpoints_dir = os.path.join(args.save_root, args.run_name)
    LOGGER.info(f"Logging to: {checkpoints_dir}")

    restore_from = args.restore_from

    print(f"Loading checkpoint from {restore_from}")
    tokenizer = AutoTokenizer.from_pretrained(restore_from)
    model = AutoModelForCausalLM.from_pretrained(restore_from, torch_dtype=torch.bfloat16,
                                                 device_map="auto", cache_dir="cache",
                                                 low_cpu_mem_usage=True,)
    model.set_attn_implementation("flash_attention_2")
    
    # Add mask tokens
    mask_tokens = [f"<mask_{i+1}>" for i in range(args.mtp_k)]
    tokenizer.add_tokens(mask_tokens)
    # Resize embeddings
    model.resize_token_embeddings(len(tokenizer))

    # Define common features schema (only columns we need)
    common_features = Features({
        'text': Value('string'),
        'codes': Sequence(Value('int64')),
        'speaker': Value('string'),
    })

    # Load maya-distill dataset (no speaker info)
    maya_dataset = load_dataset(
        "BarryFutureman/maya-distill-data-neucodec",
        split="train",
        cache_dir="/dev/shm/cache",
    )
    maya_dataset2 = load_dataset(
        "BarryFutureman/emilia-36k-female-maya-distill-neucodec",
        split="train",
        cache_dir="/dev/shm/cache",
    )
    maya_dataset = concatenate_datasets([maya_dataset, maya_dataset2])
    maya_dataset = maya_dataset.filter(data_filter)
    # Keep only needed columns and add speaker as None
    maya_dataset = maya_dataset.map(
        lambda x: {'text': x['text'], 'codes': x['codes'], 'speaker': None},
        remove_columns=maya_dataset.column_names
    )
    maya_dataset = maya_dataset.cast(common_features)

    # Load EmoDB dataset (has speaker info for contrastive training)
    emodb_dataset = load_dataset(
        "BarryFutureman/EmoDB-neucodec",
        split="train",
        cache_dir="/dev/shm/cache",
    )
    emodb_dataset = emodb_dataset.filter(data_filter)
    # Keep only needed columns
    emodb_dataset = emodb_dataset.map(
        lambda x: {'text': x['text'], 'codes': x['codes'], 'speaker': x['speaker']},
        remove_columns=emodb_dataset.column_names
    )
    emodb_dataset = emodb_dataset.cast(common_features)

    # Concatenate both datasets
    emilia_dataset = concatenate_datasets([maya_dataset, emodb_dataset])

    # Try to load validation splits
    try:
        maya_eval = load_dataset(
            "BarryFutureman/maya-distill-data-neucodec",
            split="validation",
            cache_dir="/dev/shm/cache",
        )
        maya_eval = maya_eval.filter(data_filter)
        maya_eval = maya_eval.map(
            lambda x: {'text': x['text'], 'codes': x['codes'], 'speaker': None},
            remove_columns=maya_eval.column_names
        )
        maya_eval = maya_eval.cast(common_features)
    except ValueError:
        # No validation split, take from train
        split_maya = maya_dataset.train_test_split(test_size=20, seed=args.seed)
        maya_dataset = split_maya["train"]
        maya_eval = split_maya["test"]

    try:
        emodb_eval = load_dataset(
            "BarryFutureman/EmoDB-neucodec",
            split="validation",
            cache_dir="/dev/shm/cache",
        )
        emodb_eval = emodb_eval.filter(data_filter)
        emodb_eval = emodb_eval.map(
            lambda x: {'text': x['text'], 'codes': x['codes'], 'speaker': x['speaker']},
            remove_columns=emodb_eval.column_names
        )
        emodb_eval = emodb_eval.cast(common_features)
    except ValueError:
        # No validation split, take from train
        split_emodb = emodb_dataset.train_test_split(test_size=20, seed=args.seed)
        emodb_dataset = split_emodb["train"]
        emodb_eval = split_emodb["test"]

    # Concatenate eval datasets
    eval_data = concatenate_datasets([maya_eval, emodb_eval])

    # Use simple Dataset, preprocessing moved to Collator
    train_dataset = TTSDataset(emilia_dataset)
    eval_dataset = TTSDataset(eval_data)

    print(f"Current VRAM usage: {torch.cuda.memory_allocated() / (1024 ** 3):.2f} GB")
    
    wandb.login()
    wandb.init(project="neutts-express")
    training_args = TrainingArguments(
        output_dir=checkpoints_dir,
        do_train=True,
        do_eval=True,
        eval_strategy="steps",
        eval_steps=100,
        per_device_eval_batch_size=args.per_device_train_batch_size,
        learning_rate=args.lr,
        lr_scheduler_type=getattr(args, "lr_scheduler_type", "linear"),
        # max_steps=args.max_steps,
        num_train_epochs=getattr(args, "num_epochs", 4),
        bf16=True,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        warmup_ratio=args.warmup_ratio,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        report_to="wandb",
        save_strategy="no",
        ignore_data_skip=True,
        dataloader_drop_last=True,
        remove_unused_columns=False,
        torch_compile=True,
        dataloader_num_workers=24,
        seed=args.seed,
    )

    # Create collators for train and eval (eval uses train_data for speaker index)
    train_collator = DataCollator(tokenizer, args.max_seq_len, emilia_dataset, k=args.mtp_k)
    eval_collator = DataCollator(tokenizer, args.max_seq_len, eval_data, k=args.mtp_k)

    trainer = MyTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=train_collator,
    )
    # Set eval collator separately
    trainer.eval_data_collator = eval_collator
    trainer.train()
    trainer.save_model(checkpoints_dir)


if __name__ == "__main__":
    main()
