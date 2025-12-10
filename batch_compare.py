"""
Batch testing script - Read multiple input texts from file
Quickly automate testing of multiple sentences

Usage:
py examples/batch_compare.py --input_file test_inputs.txt
"""

import argparse
import os
import shutil
from datetime import datetime
from gradio_client import Client, handle_file


def read_input_file(file_path):
    """Read input texts from file, one per line"""
    if not os.path.exists(file_path):
        print(f"✗ Input file does not exist: {file_path}")
        return []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Filter empty lines and comment lines
    inputs = []
    for line in lines:
        line = line.strip()
        if line and not line.startswith('#'):
            inputs.append(line)
    
    return inputs


def generate_audio(client, text, ref_audio, ref_text, api_name):
    """Generate single audio"""
    try:
        result = client.predict(
            handle_file(ref_audio),
            ref_text,
            text,
            api_name=api_name
        )
        
        if isinstance(result, tuple) and len(result) >= 2:
            audio_path, status = result[0], result[1]
            if audio_path and os.path.exists(audio_path):
                return audio_path, status, None
            else:
                return None, status, None
        else:
            return None, str(result), None
            
    except Exception as e:
        return None, None, str(e)


def main():
    parser = argparse.ArgumentParser(description="Batch compare TTS models from input file")
    parser.add_argument(
        "--input_file",
        type=str,
        default="test_inputs.txt",
        help="Input file with one text per line"
    )
    parser.add_argument(
        "--description",
        type=str,
        default="Female voice in their 20s with american accent. High pitch, rich timbre.",
        help="Voice description for Compare Model"
    )
    parser.add_argument(
        "--ref_audio",
        type=str,
        default="samples_needed/melina.wav",
        help="Reference audio for Ours Model"
    )
    parser.add_argument(
        "--ref_text",
        type=str,
        default="Shall I share them with you?",
        help="Reference text for Ours Model"
    )
    parser.add_argument(
        "--compare_url",
        type=str,
        default="https://14d5a3908fcab3e066.gradio.live/",
        help="Compare model URL (Maya1)"
    )
    parser.add_argument(
        "--ours_url",
        type=str,
        default="https://7e358ad01334d3208f.gradio.live/",
        help="Ours (v1) model URL"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./batch_comparison",
        help="Directory to save outputs"
    )
    parser.add_argument(
        "--test_compare",
        action="store_true",
        help="Test Compare Model"
    )
    parser.add_argument(
        "--test_ours",
        action="store_true",
        help="Test Ours Model"
    )
    args = parser.parse_args()

    # If no model specified, test both by default
    if not args.test_compare and not args.test_ours:
        args.test_compare = True
        args.test_ours = True

    # Read input file
    print("="*70)
    print("Batch Model Testing")
    print("="*70)
    
    inputs = read_input_file(args.input_file)
    
    if not inputs:
        print(f"✗ No valid input texts found")
        print(f"\nPlease create {args.input_file} file with one test text per line")
        print("Example:")
        print("  Hello world")
        print("  The quick brown fox jumps over the lazy dog")
        print("  # This is a comment, will be ignored")
        return
    
    print(f"✓ Read {len(inputs)} inputs from {args.input_file}")
    print("="*70)

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(output_dir, exist_ok=True)

    # Save input text list
    with open(os.path.join(output_dir, "inputs.txt"), "w", encoding="utf-8") as f:
        for i, text in enumerate(inputs, 1):
            f.write(f"{i}. {text}\n")

    # Initialize clients
    clients = {}
    
    if args.test_compare:
        try:
            print(f"\nConnecting to Compare Model (Maya1)...")
            clients['compare'] = Client(args.compare_url)
            print("✓ Compare Model connected successfully")
        except Exception as e:
            print(f"✗ Compare Model connection failed: {e}")
    
    if args.test_ours:
        if not os.path.exists(args.ref_audio):
            print(f"\n⚠ Warning: Reference audio does not exist: {args.ref_audio}")
            print("Skipping Ours Model test")
        else:
            try:
                print(f"\nConnecting to Ours Model...")
                clients['ours'] = Client(args.ours_url)
                print("✓ Ours Model connected successfully")
            except Exception as e:
                print(f"✗ Ours Model connection failed: {e}")

    if not clients:
        print("\n✗ No available model clients")
        return

    # Batch generation
    print("\n" + "="*70)
    print("Starting Batch Generation")
    print("="*70)

    results = []
    
    for i, text in enumerate(inputs, 1):
        print(f"\n[{i}/{len(inputs)}] {text}")
        print("-" * 70)
        
        result = {
            'index': i,
            'text': text,
            'compare': None,
            'ours': None
        }
        
        # Test Compare Model
        if 'compare' in clients:
            print("  [Compare Model] Generating...")
            try:
                audio_result = clients['compare'].predict(
                    args.description,
                    text,
                    api_name="/generate_speech"
                )
                
                if isinstance(audio_result, tuple) and len(audio_result) >= 2:
                    audio_path, status = audio_result[0], audio_result[1]
                    
                    if audio_path and os.path.exists(audio_path):
                        output_path = os.path.join(output_dir, f"compare_{i:03d}.wav")
                        shutil.copy(audio_path, output_path)
                        print(f"  ✓ Saved: compare_{i:03d}.wav")
                        print(f"    Status: {status}")
                        result['compare'] = {'path': output_path, 'status': status}
                    else:
                        print(f"  ✗ Failed: {status}")
                        result['compare'] = {'error': status}
                        
            except Exception as e:
                print(f"  ✗ Exception: {e}")
                result['compare'] = {'error': str(e)}
        
        # Test Ours Model
        if 'ours' in clients:
            print("  [Ours Model] Generating...")
            try:
                audio_result = clients['ours'].predict(
                    handle_file(args.ref_audio),
                    args.ref_text,
                    text,
                    api_name="/generate_speech"
                )
                
                if isinstance(audio_result, tuple) and len(audio_result) >= 2:
                    audio_path, status = audio_result[0], audio_result[1]
                    
                    if audio_path and os.path.exists(audio_path):
                        output_path = os.path.join(output_dir, f"ours_{i:03d}.wav")
                        shutil.copy(audio_path, output_path)
                        print(f"  ✓ Saved: ours_{i:03d}.wav")
                        print(f"    Status: {status}")
                        result['ours'] = {'path': output_path, 'status': status}
                    else:
                        print(f"  ✗ Failed: {status}")
                        result['ours'] = {'error': status}
                        
            except Exception as e:
                print(f"  ✗ Exception: {e}")
                result['ours'] = {'error': str(e)}
        
        results.append(result)

    # Generate summary report
    print("\n" + "="*70)
    print("Batch Test Summary")
    print("="*70)
    
    compare_success = sum(1 for r in results if r.get('compare') and 'path' in r['compare'])
    ours_success = sum(1 for r in results if r.get('ours') and 'path' in r['ours'])
    
    print(f"\nTotal inputs: {len(inputs)}")
    
    if 'compare' in clients:
        print(f"Compare Model success: {compare_success}/{len(inputs)} ({compare_success/len(inputs)*100:.1f}%)")
    
    if 'ours' in clients:
        print(f"Ours Model success: {ours_success}/{len(inputs)} ({ours_success/len(inputs)*100:.1f}%)")
    
    print(f"\nAll files saved to: {output_dir}")
    
    # Save detailed report
    with open(os.path.join(output_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write("Batch Test Report\n")
        f.write("="*70 + "\n")
        f.write(f"Test time: {timestamp}\n")
        f.write(f"Input file: {args.input_file}\n")
        f.write(f"Total inputs: {len(inputs)}\n\n")
        
        if 'compare' in clients:
            f.write(f"Compare Model: {compare_success}/{len(inputs)} success\n")
        if 'ours' in clients:
            f.write(f"Ours Model: {ours_success}/{len(inputs)} success\n")
        
        f.write("\nDetailed results:\n")
        f.write("-"*70 + "\n")
        
        for r in results:
            f.write(f"\n{r['index']}. {r['text']}\n")
            
            if r.get('compare'):
                if 'path' in r['compare']:
                    f.write(f"  Compare: ✓ {os.path.basename(r['compare']['path'])}\n")
                    f.write(f"           {r['compare']['status']}\n")
                else:
                    f.write(f"  Compare: ✗ {r['compare'].get('error', 'Unknown error')}\n")
            
            if r.get('ours'):
                if 'path' in r['ours']:
                    f.write(f"  Ours:    ✓ {os.path.basename(r['ours']['path'])}\n")
                    f.write(f"           {r['ours']['status']}\n")
                else:
                    f.write(f"  Ours:    ✗ {r['ours'].get('error', 'Unknown error')}\n")
    
    print(f"Detailed report: {os.path.join(output_dir, 'report.txt')}")
    print("="*70)


if __name__ == "__main__":
    main()