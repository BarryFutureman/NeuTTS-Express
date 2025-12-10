import os
import time
import gradio as gr

from neuttsair.neutts import NeuTTSAir
import soundfile as sf

# Default sample paths
DEFAULT_REF_AUDIO = "samples/dave.wav"
DEFAULT_REF_TEXT_PATH = "samples/dave.txt"

# Load default reference text
default_ref_text = ""
if os.path.exists(DEFAULT_REF_TEXT_PATH):
    with open(DEFAULT_REF_TEXT_PATH, "r") as f:
        default_ref_text = f.read().strip()

# Initialize TTS model
tts = NeuTTSAir(
    backbone_repo="BarryFutureman/NeuTTS-Express",
    backbone_device="cuda",
    codec_repo="neuphonic/distill-neucodec",
    codec_device="cuda"
)

def generate_speech(ref_audio_path, ref_text, input_text, temperature, top_k, top_p):
    """Generate speech from input text using reference audio and text."""
    if ref_audio_path is None:
        return None, "Please upload a reference audio file."
    
    if not ref_text.strip():
        return None, "Please enter reference text."
    
    if not input_text.strip():
        return None, "Please enter input text to synthesize."
    
    try:
        start_time = time.time()
        
        # Encode reference audio
        ref_codes = tts.encode_reference(ref_audio_path)
        
        # Generate speech
        wav = tts.infer(input_text, ref_codes, ref_text.strip(), temperature, top_k, top_p)
        
        end_time = time.time()
        
        # Calculate stats
        duration = end_time - start_time
        audio_duration = len(wav) / 24000
        rtf = duration / audio_duration if audio_duration > 0 else 0
        
        status = f"✅ Generated! RTF: {rtf:.3f}, Time: {duration:.2f}s, Audio: {audio_duration:.2f}s"
        
        return (24000, wav), status
    
    except Exception as e:
        return None, f"❌ Error: {str(e)}"

# Build Gradio interface
with gr.Blocks(title="NeuTTS Web UI") as demo:
    gr.Markdown("# NeuTTS Express")
    
    with gr.Row():
        with gr.Column():
            ref_audio = gr.Audio(label="Reference Audio", type="filepath", value=DEFAULT_REF_AUDIO)
            ref_text = gr.Textbox(label="Reference Text", placeholder="Enter the transcript of the reference audio...", value=default_ref_text)
            input_text = gr.Textbox(label="Input Text", placeholder="Enter the text you want to synthesize...", lines=3)
            
            with gr.Row():
                temperature = gr.Slider(minimum=0.1, maximum=2.0, value=1.2, step=0.1, label="Temperature")
                top_k = gr.Slider(minimum=1, maximum=768, value=50, step=1, label="Top-K")
                top_p = gr.Slider(minimum=0.1, maximum=1.0, value=0.9, step=0.05, label="Top-P")
            
            generate_btn = gr.Button("Generate", variant="primary")
            
            gr.Markdown("Possible tags `(neutral)`, `(happy)`, `(sad)`, `(angry)`, `(surprised)`, `(disgusted)`, `(fearful)`, `(giggle)`, `(gasp)`, `(exhale)`, `(laugh)`, `(chuckle)`, `(sign)`")
        
        with gr.Column():
            output_audio = gr.Audio(label="Generated Audio", type="numpy")
            status_text = gr.Textbox(label="Status", interactive=False)
    
    generate_btn.click(
        fn=generate_speech,
        inputs=[ref_audio, ref_text, input_text, temperature, top_k, top_p],
        outputs=[output_audio, status_text]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7899, share=True, num_workers=8)