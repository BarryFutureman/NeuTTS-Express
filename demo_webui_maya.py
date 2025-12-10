import time
import torch
import numpy as np
import gradio as gr
from snac import SNAC
from transformers import AutoModelForCausalLM, AutoTokenizer

# --- Config ---
MODEL_NAME = "maya-research/maya1"
CACHE_DIR = "/virtual/my_tmp"

# --- Token IDs ---
CODE_START_TOKEN_ID = 128257
CODE_END_TOKEN_ID = 128258
CODE_TOKEN_OFFSET = 128266
SNAC_MIN_ID = 128266
SNAC_MAX_ID = 156937
SOH_ID = 128259
EOH_ID = 128260
SOA_ID = 128261
TEXT_EOT_ID = 128009

# --- Load models ---
print("Loading Maya model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.bfloat16, device_map="auto", cache_dir=CACHE_DIR
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz", cache_dir="cache").eval().to("cuda")
print("Models loaded!")

def build_prompt(text: str, description: str) -> str:
    soh = tokenizer.decode([SOH_ID])
    eoh = tokenizer.decode([EOH_ID])
    soa = tokenizer.decode([SOA_ID])
    sos = tokenizer.decode([CODE_START_TOKEN_ID])
    eot = tokenizer.decode([TEXT_EOT_ID])
    bos = tokenizer.bos_token
    return soh + bos + f'<description="{description}"> {text}' + eot + eoh + soa + sos

def extract_snac_codes(token_ids: list) -> list:
    try:
        eos_idx = token_ids.index(CODE_END_TOKEN_ID)
    except ValueError:
        eos_idx = len(token_ids)
    return [t for t in token_ids[:eos_idx] if SNAC_MIN_ID <= t <= SNAC_MAX_ID]

def unpack_snac_from_7(snac_tokens: list) -> list:
    if snac_tokens and snac_tokens[-1] == CODE_END_TOKEN_ID:
        snac_tokens = snac_tokens[:-1]
    frames = len(snac_tokens) // 7
    snac_tokens = snac_tokens[:frames * 7]
    if frames == 0:
        return [[], [], []]
    l1, l2, l3 = [], [], []
    for i in range(frames):
        s = snac_tokens[i*7:(i+1)*7]
        l1.append((s[0] - CODE_TOKEN_OFFSET) % 4096)
        l2.extend([(s[1] - CODE_TOKEN_OFFSET) % 4096, (s[4] - CODE_TOKEN_OFFSET) % 4096])
        l3.extend([(s[2] - CODE_TOKEN_OFFSET) % 4096, (s[3] - CODE_TOKEN_OFFSET) % 4096,
                   (s[5] - CODE_TOKEN_OFFSET) % 4096, (s[6] - CODE_TOKEN_OFFSET) % 4096])
    return [l1, l2, l3]

def generate_audio(text: str, description: str):
    prompt = build_prompt(text, description)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        outputs = model.generate(
            **inputs, max_new_tokens=2048, min_new_tokens=28,
            temperature=0.4, top_p=0.9, repetition_penalty=1.1,
            do_sample=True, eos_token_id=CODE_END_TOKEN_ID,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated_ids = outputs[0, inputs['input_ids'].shape[1]:].tolist()
    snac_tokens = extract_snac_codes(generated_ids)
    if len(snac_tokens) < 7:
        return np.zeros(24000, dtype=np.float32), 24000
    levels = unpack_snac_from_7(snac_tokens)
    codes_tensor = [torch.tensor(l, dtype=torch.long, device="cuda").unsqueeze(0) for l in levels]
    with torch.inference_mode():
        z_q = snac_model.quantizer.from_codes(codes_tensor)
        audio = snac_model.decoder(z_q)[0, 0].cpu().numpy()
    if len(audio) > 2048:
        audio = audio[2048:]
    return audio, 24000

def generate_speech(description, input_text):
    """Generate speech from input text using speaker description."""
    if not description.strip():
        return None, "Please enter a speaker description."
    
    if not input_text.strip():
        return None, "Please enter input text to synthesize."
    
    try:
        torch.cuda.synchronize()
        start_time = time.perf_counter()
        
        wav, sr = generate_audio(input_text.strip(), description.strip())
        
        torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        # Calculate stats
        duration = end_time - start_time
        audio_duration = len(wav) / sr
        rtf = duration / audio_duration if audio_duration > 0 else 0
        
        status = f"✅ Generated! RTF: {rtf:.3f}, Time: {duration:.2f}s, Audio: {audio_duration:.2f}s"
        
        return (sr, wav), status
    
    except Exception as e:
        return None, f"❌ Error: {str(e)}"

# Example descriptions
EXAMPLE_DESCRIPTIONS = [
    "Female voice in their 20s with american accent. High pitch, rich timbre.",
    "Male voice in their 30s with british accent. Low pitch, warm timbre.",
    "Female voice in their 40s with neutral accent. Medium pitch, clear timbre.",
    "Male voice in their 50s with american accent. Deep pitch, authoritative tone.",
]

# Build Gradio interface
with gr.Blocks(title="Maya TTS Web UI") as demo:
    gr.Markdown("# Maya TTS")
    gr.Markdown("Generate speech using speaker description (no reference audio needed)")
    
    with gr.Row():
        with gr.Column():
            description = gr.Textbox(
                label="Speaker Description",
                placeholder="Describe the speaker voice...",
                value=EXAMPLE_DESCRIPTIONS[0],
                lines=2
            )
            gr.Examples(
                examples=[[desc] for desc in EXAMPLE_DESCRIPTIONS],
                inputs=[description],
                label="Example Descriptions"
            )
            input_text = gr.Textbox(
                label="Input Text",
                placeholder="Enter the text you want to synthesize...",
                lines=3
            )
            generate_btn = gr.Button("Generate", variant="primary")
        
        with gr.Column():
            output_audio = gr.Audio(label="Generated Audio", type="numpy")
            status_text = gr.Textbox(label="Status", interactive=False)
    
    generate_btn.click(
        fn=generate_speech,
        inputs=[description, input_text],
        outputs=[output_audio, status_text]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7879, share=True)