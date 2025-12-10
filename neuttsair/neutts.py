from typing import Generator
from pathlib import Path
import librosa
import numpy as np
import torch
import re
from neucodec import NeuCodec, DistillNeuCodec
from phonemizer.backend import EspeakBackend
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
from threading import Thread


def _linear_overlap_add(frames: list[np.ndarray], stride: int) -> np.ndarray:
    # original impl --> https://github.com/facebookresearch/encodec/blob/main/encodec/utils.py
    assert len(frames)
    dtype = frames[0].dtype
    shape = frames[0].shape[:-1]

    total_size = 0
    for i, frame in enumerate(frames):
        frame_end = stride * i + frame.shape[-1]
        total_size = max(total_size, frame_end)

    sum_weight = np.zeros(total_size, dtype=dtype)
    out = np.zeros(*shape, total_size, dtype=dtype)

    offset: int = 0
    for frame in frames:
        frame_length = frame.shape[-1]
        t = np.linspace(0, 1, frame_length + 2, dtype=dtype)[1:-1]
        weight = np.abs(0.5 - (t - 0.5))

        out[..., offset : offset + frame_length] += weight * frame
        sum_weight[offset : offset + frame_length] += weight
        offset += stride
    assert sum_weight.min() > 0
    return out / sum_weight


class NeuTTSAir:

    def __init__(
        self,
        backbone_repo="neuphonic/neutts-air",
        backbone_device="cpu",
        codec_repo="neuphonic/neucodec",
        codec_device="cpu",
    ):

        # Consts
        self.sample_rate = 24_000
        self.max_context = 2048
        self.hop_length = 480
        self.streaming_overlap_frames = 3  # Increased overlap for smoother transitions
        self.streaming_frames_per_chunk = 100
        self.streaming_lookforward = 2  # Reduced lookahead to minimize delay
        self.streaming_lookback = 50
        self.streaming_stride_samples = self.streaming_frames_per_chunk * self.hop_length

        # onnx flag
        self._is_onnx_codec = False

        # HF tokenizer
        self.tokenizer = None

        # Load phonemizer + models
        print("Loading phonemizer...")
        self.phonemizer = EspeakBackend(
            language="en-us", preserve_punctuation=True, with_stress=True
        )

        self._load_backbone(backbone_repo, backbone_device)

        self._load_codec(codec_repo, codec_device)

    def _load_backbone(self, backbone_repo, backbone_device):
        print(f"Loading backbone from: {backbone_repo} on {backbone_device} ...")

        self.tokenizer = AutoTokenizer.from_pretrained(backbone_repo, cache_dir="cache")
        self.backbone = AutoModelForCausalLM.from_pretrained(backbone_repo, cache_dir="cache").to(
            torch.device(backbone_device)
        )

    def _load_codec(self, codec_repo, codec_device):

        print(f"Loading codec from: {codec_repo} on {codec_device} ...")
        match codec_repo:
            case "neuphonic/neucodec":
                self.codec = NeuCodec.from_pretrained(codec_repo, cache_dir="cache")
                self.codec.eval().to(codec_device)
            case "neuphonic/distill-neucodec":
                self.codec = DistillNeuCodec.from_pretrained(codec_repo)
                self.codec.eval().to(codec_device)
            case "neuphonic/neucodec-onnx-decoder":

                if codec_device != "cpu":
                    raise ValueError("Onnx decoder only currently runs on CPU.")

                try:
                    from neucodec import NeuCodecOnnxDecoder
                except ImportError as e:
                    raise ImportError(
                        "Failed to import the onnx decoder."
                        " Ensure you have onnxruntime installed as well as neucodec >= 0.0.4."
                    ) from e

                self.codec = NeuCodecOnnxDecoder.from_pretrained(codec_repo)
                self._is_onnx_codec = True

            case _:
                raise ValueError(
                    "Invalid codec repo! Must be one of:"
                    " 'neuphonic/neucodec', 'neuphonic/distill-neucodec',"
                    " 'neuphonic/neucodec-onnx-decoder'."
                )

    def infer(
        self,
        text: str,
        ref_codes: np.ndarray | torch.Tensor,
        ref_text: str,
        temperature: float = 1.2,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> np.ndarray:
        """
        Perform inference to generate speech from text using the TTS model and reference audio.

        Args:
            text (str): Input text to be converted to speech.
            ref_codes (np.ndarray | torch.tensor): Encoded reference.
            ref_text (str): Reference text for reference audio. Defaults to None.
            temperature (float): Sampling temperature. Defaults to 1.2.
            top_k (int): Top-k sampling parameter. Defaults to 50.
            top_p (float): Top-p (nucleus) sampling parameter. Defaults to 0.9.
        Returns:
            np.ndarray: Generated speech waveform.
        """

        # Generate tokens
        prompt_ids = self._apply_chat_template(ref_codes, ref_text, text)
        output_str = self._infer_torch(prompt_ids, temperature, top_k, top_p)

        # Decode
        wav = self._decode(output_str)

        return wav
    
    def infer_stream(self, text: str, ref_codes: np.ndarray | torch.Tensor, ref_text: str,
                     temperature: float = 1.2, top_k: int = 50, top_p: float = 0.9) -> Generator[np.ndarray, None, None]:
        """
        Perform streaming inference to generate speech from text.

        Args:
            text (str): Input text to be converted to speech.
            ref_codes (np.ndarray | torch.Tensor): Encoded reference.
            ref_text (str): Reference text for reference audio.
            temperature (float): Sampling temperature. Defaults to 1.2.
            top_k (int): Top-k sampling parameter. Defaults to 50.
            top_p (float): Top-p (nucleus) sampling parameter. Defaults to 0.9.
        Yields:
            np.ndarray: Generated speech waveform chunks.
        """
        prompt_ids = self._apply_chat_template(ref_codes, ref_text, text)
        yield from self._infer_stream_torch(prompt_ids, ref_codes, temperature, top_k, top_p)

    def _infer_stream_torch(
        self,
        prompt_ids: list[int],
        ref_codes: np.ndarray | torch.Tensor,
        temperature: float = 1.2,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> Generator[np.ndarray, None, None]:
        """Stream inference using manual token-by-token generation."""
        
        prompt_tensor = torch.tensor(prompt_ids).unsqueeze(0).to(self.backbone.device)
        speech_end_id = self.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>")
        
        # Initialize caches
        audio_cache: list[np.ndarray] = []
        token_cache: list[str] = [f"<|speech_{idx}|>" for idx in ref_codes]
        n_decoded_samples: int = 0
        n_decoded_tokens: int = len(ref_codes)
        
        # Manual generation loop
        input_ids = prompt_tensor
        past_key_values = None
        
        with torch.no_grad():
            for _ in range(self.max_context - len(prompt_ids)):
                # Forward pass
                outputs = self.backbone(
                    input_ids=input_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                
                past_key_values = outputs.past_key_values
                logits = outputs.logits[:, -1, :]
                
                # Sample next token
                logits = logits / temperature
                
                # Top-k filtering
                if top_k > 0:
                    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                    logits[indices_to_remove] = float('-inf')
                
                # Top-p filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = float('-inf')
                
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Check for end token
                if next_token.item() == speech_end_id:
                    break
                
                # Decode token and add to cache
                token_str = self.tokenizer.decode(next_token[0], skip_special_tokens=False)
                match = re.search(r"<\|speech_\d+\|>", token_str)
                if match:
                    token_cache.append(match.group())
                
                # Next iteration only needs the new token (KV cache handles history)
                input_ids = next_token
                
                # Check if we have enough tokens to decode a chunk
                if len(token_cache) - n_decoded_tokens >= self.streaming_frames_per_chunk + self.streaming_lookforward:
                    # Decode chunk (runs on GPU, but generation is paused)
                    tokens_start = max(
                        n_decoded_tokens - self.streaming_lookback - self.streaming_overlap_frames,
                        0
                    )
                    tokens_end = (
                        n_decoded_tokens
                        + self.streaming_frames_per_chunk
                        + self.streaming_lookforward
                        + self.streaming_overlap_frames
                    )
                    sample_start = (n_decoded_tokens - tokens_start) * self.hop_length
                    sample_end = (
                        sample_start
                        + (self.streaming_frames_per_chunk + 2 * self.streaming_overlap_frames) * self.hop_length
                    )
                    
                    curr_codes = token_cache[tokens_start:tokens_end]
                    speech_ids = [int(num) for num in re.findall(r"<\|speech_(\d+)\|>", "".join(curr_codes))]
                    
                    if speech_ids:
                        recon = self._decode_codes(speech_ids)
                        recon = recon[sample_start:sample_end]
                        audio_cache.append(recon)
                        
                        processed_recon = _linear_overlap_add(
                            audio_cache, stride=self.streaming_stride_samples
                        )
                        new_samples_end = len(audio_cache) * self.streaming_stride_samples
                        processed_recon = processed_recon[n_decoded_samples:new_samples_end]
                        n_decoded_samples = new_samples_end
                        n_decoded_tokens += self.streaming_frames_per_chunk
                        
                        yield processed_recon
        
        # Final chunk for remaining tokens
        remaining_tokens = len(token_cache) - n_decoded_tokens
        if remaining_tokens > 0:
            tokens_start = max(
                len(token_cache) - (self.streaming_lookback + self.streaming_overlap_frames + remaining_tokens),
                0
            )
            sample_start = (
                len(token_cache) - tokens_start - remaining_tokens - self.streaming_overlap_frames
            ) * self.hop_length
            
            curr_codes = token_cache[tokens_start:]
            speech_ids = [int(num) for num in re.findall(r"<\|speech_(\d+)\|>", "".join(curr_codes))]
            
            if speech_ids:
                recon = self._decode_codes(speech_ids)
                recon = recon[sample_start:]
                audio_cache.append(recon)
                
                processed_recon = _linear_overlap_add(audio_cache, stride=self.streaming_stride_samples)
                processed_recon = processed_recon[n_decoded_samples:]
                yield processed_recon

    def _decode_codes(self, speech_ids: list[int]) -> np.ndarray:
        """Decode a list of speech token IDs to audio."""
        if len(speech_ids) == 0:
            return np.array([], dtype=np.float32)
        
        if self._is_onnx_codec:
            codes = np.array(speech_ids, dtype=np.int32)[np.newaxis, np.newaxis, :]
            recon = self.codec.decode_code(codes)
        else:
            with torch.no_grad():
                codes = torch.tensor(speech_ids, dtype=torch.long)[None, None, :].to(
                    self.codec.device
                )
                recon = self.codec.decode_code(codes).cpu().numpy()
        
        return recon[0, 0, :]

    def encode_reference(self, ref_audio_path: str | Path):
        wav, _ = librosa.load(ref_audio_path, sr=16000, mono=True)
        wav_tensor = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0)  # [1, 1, T]
        with torch.no_grad():
            ref_codes = self.codec.encode_code(audio_or_path=wav_tensor).squeeze(0).squeeze(0)
        return ref_codes

    def _decode(self, codes: str):

        # Extract speech token IDs using regex
        speech_ids = [int(num) for num in re.findall(r"<\|speech_(\d+)\|>", codes)]

        if len(speech_ids) > 0:

            # Onnx decode
            if self._is_onnx_codec:
                codes = np.array(speech_ids, dtype=np.int32)[np.newaxis, np.newaxis, :]
                recon = self.codec.decode_code(codes)

            # Torch decode
            else:
                with torch.no_grad():
                    codes = torch.tensor(speech_ids, dtype=torch.long)[None, None, :].to(
                        self.codec.device
                    )
                    recon = self.codec.decode_code(codes).cpu().numpy()

            return recon[0, 0, :]
        else:
            raise ValueError("No valid speech tokens found in the output.")

    def _to_phones(self, text: str) -> str:
        # Find all parenthesized content with their positions
        pattern = r'\([^)]*\)'
        preserved_matches = list(re.finditer(pattern, text))
        
        if not preserved_matches:
            # No parentheses, just phonemize directly
            phones = self.phonemizer.phonemize([text])[0]
            phones = " ".join(phones.split())
            return phones
        
        # Split text by parenthesized content
        parts = re.split(pattern, text)
        preserved_texts = [m.group() for m in preserved_matches]
        
        # Phonemize only the non-parenthesized parts
        phonemized_parts = []
        for part in parts:
            if part.strip():
                phonemized = self.phonemizer.phonemize([part])[0]
                phonemized = " ".join(phonemized.split())
                phonemized_parts.append(phonemized)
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

    def _apply_chat_template(
        self, ref_codes: list[int], ref_text: str, input_text: str
    ) -> list[int]:

        # Store original texts for debug output
        original_ref_text = ref_text
        original_input_text = input_text
        
        phonemized_text = self._to_phones(ref_text) + " " + self._to_phones(input_text)
        speech_replace = self.tokenizer.convert_tokens_to_ids("<|SPEECH_REPLACE|>")
        speech_gen_start = self.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_START|>")
        text_replace = self.tokenizer.convert_tokens_to_ids("<|TEXT_REPLACE|>")
        text_prompt_start = self.tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_START|>")
        text_prompt_end = self.tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_END|>")

        input_ids = self.tokenizer.encode(phonemized_text, add_special_tokens=False)
        chat = """user: Convert the text to speech:<|TEXT_REPLACE|>\nassistant:<|SPEECH_REPLACE|>"""
        ids = self.tokenizer.encode(chat)

        text_replace_idx = ids.index(text_replace)
        ids = (
            ids[:text_replace_idx]
            + [text_prompt_start]
            + input_ids
            + [text_prompt_end]
            + ids[text_replace_idx + 1 :]  # noqa
        )

        speech_replace_idx = ids.index(speech_replace)
        codes_str = "".join([f"<|speech_{i}|>" for i in ref_codes])
        codes = self.tokenizer.encode(codes_str, add_special_tokens=False)
        ids = ids[:speech_replace_idx] + [speech_gen_start] + list(codes)

        # Debug: Convert IDs back to text to see the context
        debug_text = self.tokenizer.decode(ids, skip_special_tokens=False)
        # Collapse speech tokens for readability
        speech_token_pattern = r'<\|speech_\d+\|>'
        debug_text_collapsed = re.sub(
            r'(<\|speech_\d+\|>)+',
            lambda m: f"[{len(re.findall(speech_token_pattern, m.group()))} speech tokens]",
            debug_text
        )
        print(f"\nOriginal ref_text: {original_ref_text}")
        print(f"Original input_text: {original_input_text}")
        print(f"Final context:\n{debug_text_collapsed}")

        return ids

    def _infer_torch(
        self,
        prompt_ids: list[int],
        temperature: float = 1.2,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> str:
        prompt_tensor = torch.tensor(prompt_ids).unsqueeze(0).to(self.backbone.device)
        speech_end_id = self.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>")
        with torch.no_grad():
            output_tokens = self.backbone.generate(
                prompt_tensor,
                max_length=self.max_context,
                eos_token_id=speech_end_id,
                do_sample=True,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                use_cache=True,
                min_new_tokens=50,
            )
        input_length = prompt_tensor.shape[-1]
        output_str = self.tokenizer.decode(
            output_tokens[0, input_length:].cpu().numpy().tolist(), add_special_tokens=False
        )
        return output_str