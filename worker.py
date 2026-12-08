# speech_server: an ebook2audiobook (e2a) TTS custom engine that can handle requests from e2a and pass them to a TTS server that is hosted outside the e2a container.
# This is useful for those who have a small cluster of GPUs or have a dedicated box for processing AI tasks.
# You can specify (almost) any TTS engine's URL that uses OpenAI-compatible API (vLLM-Omni, OpenVINO Model Server,
# Kokoro-FastAPI, Speaches, LocalAI, ...).
import os, sys, json, struct, argparse, urllib.request, urllib.error

# Location of config.json
PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))

def read_config()->dict:
    # Read config.json
    with open(os.path.join(PLUGIN_DIR, 'config.json'), encoding='utf-8') as f:
        return json.load(f)

def send(to_e2a, message:dict)->None:
    # Sends one message to e2a: one JSON object per line
    to_e2a.write(json.dumps(message) + '\n')
    to_e2a.flush()

def wav_samplerate(file:str)->int:
    # Reads the sample rate from a WAV file. Python's wave module only reads 16-bit WAV, but some servers
    # answer 32-bit float WAV (OpenVINO Model Server), so the "fmt " chunk is read directly: bytes 4-8
    with open(file, 'rb') as f:
        if f.read(4) != b'RIFF':
            raise RuntimeError(f'the server did not answer with a WAV file ({file})')
        f.read(8)
        while True:
            header = f.read(8)
            if len(header) < 8:
                raise RuntimeError(f'no format chunk in {file}')
            chunk_id, size = header[:4], struct.unpack('<I', header[4:])[0]
            if chunk_id == b'fmt ':
                return struct.unpack('<I', f.read(8)[4:8])[0]
            f.seek(size + size % 2, 1)

def request_body(config:dict, text:str, language:str, voice:str, model:str)->dict:
    # The JSON sent for one text: the standard fields that are set in config.json (the voice and model chosen in e2a,
    # from plugin.json's "voices" and "models", instead of config.json's), then the server's own extras
    body = {'input': text, 'response_format': 'wav'}
    for field in ['model', 'voice', 'instructions']:
        if config.get(field):
            body[field] = config[field]
    if voice:
        body['voice'] = voice
    if model:
        body['model'] = model
    # the language name the server wants, mapped from e2a's code in plugin.json ("eng" -> "english")
    if config.get('send_language') and language:
        body['language'] = language
    for field, value in config.get('extra', {}).items():
        body[field] = value
    return body

def make_audio(config:dict, text:str, language:str, voice:str, model:str, file:str)->int:
    # Send the TTS request, write the WAV it answers into file and return its sample rate
    headers = {'Content-Type': 'application/json'}
    if config.get('api_key'):
        headers['Authorization'] = f"Bearer {config['api_key']}"
    data = json.dumps(request_body(config, text, language, voice, model)).encode('utf-8')
    request = urllib.request.Request(config['url'], data=data, headers=headers, method='POST')
    try:
        with urllib.request.urlopen(request, timeout=config.get('timeout_seconds', 300)) as response:
            audio = response.read()
    except urllib.error.HTTPError as e:
        # body contains the error message
        detail = e.read().decode('utf-8', errors='replace')[:300]
        raise RuntimeError(f"the server answered {e.code} for {config['url']}: {detail}")
    with open(file, 'wb') as f:
        f.write(audio)
    # read the sample rate back from the WAV header
    return wav_samplerate(file)

def main()->None:
    # e2a can pass a "device", but this plugin ignores it
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    # keep stdout for the messages to e2a; print() goes to stderr, which e2a shows in its log
    to_e2a = sys.stdout
    sys.stdout = sys.stderr
    # 1. read the settings
    try:
        config = read_config()
        print(f"speech_server: {config['url']}, model {config.get('model') or '-'}, voice {config.get('voice') or '-'} "
              f"(e2a device {args.device} not used: the server has its own)")
    except Exception as e:
        send(to_e2a, {'ready': False, 'error': f'{type(e).__name__}: {e}'})
        sys.exit(1)
    send(to_e2a, {'ready': True, 'samplerate': 24000, 'device': 'server'})
    # 2. answer requests until e2a closes our input
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            if request.get('op') != 'tts':
                send(to_e2a, {'ok': False, 'error': f"unknown op {request.get('op')}"})
                continue
            # e2a sends one of plugin.json's voice names, or a voice file path / null when none was chosen
            voice = request.get('voice')
            if voice and (os.sep in voice or '/' in voice):
                voice = None
            samplerate = make_audio(config, request['text'], request.get('language'), voice, request.get('model'),
                                    request['file'])
            send(to_e2a, {'ok': True, 'samplerate': samplerate})
        except Exception as e:
            send(to_e2a, {'ok': False, 'error': f'{type(e).__name__}: {e}'})

if __name__ == '__main__':
    main()
