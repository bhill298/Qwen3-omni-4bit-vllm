# Qwen3-Omni on vLLM

Run `cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit` on Windows with WSL2, Docker and an RTX 5090. The image includes audio dependencies and patches for Marlin MoE atomics and the vision wrapper on Blackwell (`sm_120`).

## Build the image and download the model

```bash
docker build -t vllm-qwen3omni-patched:latest .
git clone https://huggingface.co/cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit
```

## Store the weights and compiler cache

Use Docker volumes to avoid reading the weights across the Windows / WSL filesystem boundary on each startup. Run these commands in PowerShell from the directory containing the model folder. Repeat the copy if you update the weights.

```powershell
docker volume create qwen_model_cache
docker volume create vllm_compiler_cache
docker run --rm -v "${PWD}\Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit:/source_model" -v qwen_model_cache:/model alpine cp -r /source_model/. /model/
```

## Running the server

Set `QWEN_MEDIA_DIR` to the folder you want to mount as `/media`. The [Windows launcher](run_qwen_omni_vllm.template.bat) starts the server and requests sleep once it loads. To leave the server awake for interactive use, run this in Command Prompt, substituting your media folder.

```cmd
set "QWEN_MEDIA_DIR=C:\path\to\media"
docker run --gpus all --name vllm-qwen-omni --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --rm -it -v qwen_model_cache:/model -v vllm_compiler_cache:/root/.cache/vllm -v "%QWEN_MEDIA_DIR%:/media" -p 8000:8000 -e VLLM_SERVER_DEV_MODE=1 vllm-qwen3omni-patched:latest /model --trust-remote-code --tensor-parallel-size 1 --max-model-len 16384 --max-num-seqs 2 --disable-custom-all-reduce --enable-sleep-mode --allowed-local-media-path /media
```

The server accepts up to two sequences at a time with a 16,384-token context. Longer videos may need more context, which uses more VRAM.

## Send a request

Use `file:///media/...` for files under the mounted folder. For small images you can also send Base64 directly. Encoding large files this way increases request size and memory use.

### Text
```bash
curl -s -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "/model", "messages": [{"role": "user", "content": "Explain quantum computing in one sentence."}], "max_tokens": 50, "temperature": 0.7}'
```

### Image in the mounted folder
```python
import requests

payload = {
    "model": "/model",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image."},
                {"type": "image_url", "image_url": {"url": "file:///media/image.jpeg"}}
            ]
        }
    ]
}
response = requests.post("http://localhost:8000/v1/chat/completions", json=payload)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

### Base64 image
```python
import requests, base64

def encode_file(file_path):
    with open(file_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')

payload = {
    "model": "/model",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encode_file('image.jpeg')}"}}
            ]
        }
    ]
}
response = requests.post("http://localhost:8000/v1/chat/completions", json=payload)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

### Video with audio

For this server, send video frames and their audio track as separate inputs. Run the following command in the mounted media folder.

```bash
ffmpeg -i video.mp4 -y audio.wav
```

Send both files in the same request.
```python
import requests

payload = {
    "model": "/model",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this video in detail, including the audio/sounds."},
                # reads the files directly from the disk
                {"type": "video_url", "video_url": {"url": "file:///media/video.mp4"}},
                {"type": "audio_url", "audio_url": {"url": "file:///media/audio.wav"}}
            ]
        }
    ]
}
response = requests.post("http://localhost:8000/v1/chat/completions", json=payload)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

## Sleep and wake

Sleep lets other applications use GPU memory while the container stays running. Check `/is_sleeping` for the server state and `nvidia-smi` for actual memory use. Wake the server before sending another request.

```sh
curl -X POST http://localhost:8000/sleep
curl http://localhost:8000/is_sleeping
curl -X POST http://localhost:8000/wake_up
```

## Batch processing

The [Qwen3-Omni skill](skills/qwen3-omni/SKILL.md) includes a Python script for processing multiple files. Install `requests` and make sure `ffmpeg` and `ffprobe` are on PATH. Put the media in `QWEN_MEDIA_DIR` and run the script from a shell where that variable is set.

```sh
python skills/qwen3-omni/scripts/qwen3_omni_batch.py --help
python skills/qwen3-omni/scripts/qwen3_omni_batch.py tasks.json
```

The script unloads models from llama.cpp, wakes vLLM, processes the batch and puts vLLM back to sleep. Use `--skip-llama-unload` to keep llama.cpp models loaded and leave vLLM awake after the batch.

`LLAMA_SERVER_URL` defaults to `http://localhost:8099` and `VLLM_SERVER_URL` to `http://localhost:8000`.

If you see a `rotary_kernel` compilation warning during inference, see [vLLM issue 43009](https://github.com/vllm-project/vllm/issues/43009).
