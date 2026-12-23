"""Cohere's own code on the CPU, to compare with. Needs torch, transformers and soundfile.

reference.py texts MODEL_DIR WAV...       texts and speed (LANGUAGE=de, MODE=verbatim, THREADS=8)
reference.py steps MODEL_DIR WAV OUT_DIR  the values after every layer, for examples/compare.rs"""
import json, os, sys, time
import soundfile, torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

what, folder, *files = sys.argv[1:]
language, mode = os.environ.get("LANGUAGE"), os.environ.get("MODE", "clean")
torch.set_num_threads(int(os.environ.get("THREADS", 8)))
processor = AutoProcessor.from_pretrained(folder)
processor.feature_extractor.dither = 0.0
model = AutoModelForSpeechSeq2Seq.from_pretrained(folder, dtype=torch.float32).eval()


def request(file):
    sound, rate = soundfile.read(file, dtype="float32")
    assert rate == 16000 and sound.ndim == 1, "16 kHz and one channel, please"
    return sound, processor.apply_transcription_request(sound, language=language, transcript_mode=mode)


def texts():
    took = seconds = 0
    for file in files:
        start = time.time()
        with torch.inference_mode():
            sound, inputs = request(file)
            pieces = inputs["audio_chunk_index"]
            text = processor.decode(model.generate(**inputs, max_length=512), skip_special_tokens=True, audio_chunk_index=pieces)[0]
        took += time.time() - start
        seconds += len(sound) / 16000
        print(json.dumps({"file": file, "text": text}, ensure_ascii=False))
    print(f"{seconds:.0f} s of audio in {took:.2f} s, {seconds / took:.0f}x real time", file=sys.stderr)


def steps():
    file, out = files
    os.makedirs(out, exist_ok=True)

    def put(name, value):
        value.detach().float().squeeze(0).numpy().astype("<f4").tofile(f"{out}/{name}.f32")

    _, inputs = request(file)
    put("features", inputs["input_features"][:, : int(inputs["attention_mask"].sum())])
    encoder = model.model.encoder
    named = {"subsampled": encoder.subsampler} | {f"layer{i}": layer for i, layer in enumerate(encoder.layers)}
    for name, module in named.items():
        module.register_forward_hook(lambda _, a, value, name=name: put(name, value))
    with torch.inference_mode():
        done = model.generate(**inputs, max_length=512, output_logits=True, return_dict_in_generate=True)
    put("logits", torch.stack(done.logits, 1))
    print(processor.decode(done.sequences, skip_special_tokens=True)[0])


{"texts": texts, "steps": steps}[what]()
