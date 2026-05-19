import os
import wave
import argparse
import queue
import threading
import datetime
import sys

import sounddevice as sd
import numpy as np

# Default settings
SAMPLE_RATE = 44100       # samples per second
CHANNELS = 1              # mono (use 2 for stereo)
SAMPLE_WIDTH = 2          # bytes per sample for int16

def ensure_notes_folder(path="notes"):
    os.makedirs(path, exist_ok=True)
    return path

def make_filename(prefix="note", folder="notes", ext=".wav"):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(folder, f"{prefix}_{timestamp}{ext}")

def int16_to_bytes(data: np.ndarray) -> bytes:
    """Convert an int16 numpy array to bytes suitable for wave.writeframes."""
    return data.tobytes()

def record_stream_to_wav(filename: str, duration: float = None,
                         samplerate: int = SAMPLE_RATE, channels: int = CHANNELS):
    """
    Record audio from default input device and save to filename.
    If duration is None, recording keeps going until stop_event is set (press Enter).
    """

    q = queue.Queue()
    stop_event = threading.Event()

    # Callback for the InputStream: put raw int16 frames into the queue
    def callback(indata, frames, time, status):
        if status:
            # print status as a non-fatal warning
            print(f"InputStream status: {status}", file=sys.stderr)
        # convert float32 input to int16 if necessary, else ensure dtype int16
        if indata.dtype == np.float32:
            # clip and convert
            data16 = np.int16(np.clip(indata, -1.0, 1.0) * 32767)
        else:
            data16 = indata.astype(np.int16)
        q.put(data16.copy())

    # open wave file and write header
    with wave.open(filename, mode='wb') as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(samplerate)

        try:
            with sd.InputStream(samplerate=samplerate,
                                channels=channels,
                                dtype='int16',
                                callback=callback):
                print(f"Recording started -> {filename}")
                if duration is not None:
                    # fixed-duration recording
                    seconds_remaining = duration
                    BLOCK_SECONDS = 0.5
                    while seconds_remaining > 0:
                        try:
                            block = q.get(timeout=BLOCK_SECONDS + 0.1)
                            wf.writeframes(int16_to_bytes(block))
                        except queue.Empty:
                            # no block yet, continue waiting
                            pass
                        seconds_remaining -= BLOCK_SECONDS
                else:
                    # record until stop_event is set by user (Enter)
                    # start a thread to listen for Enter
                    def wait_for_enter():
                        input("Press Enter to stop recording...\n")
                        stop_event.set()

                    t = threading.Thread(target=wait_for_enter, daemon=True)
                    t.start()
                    while not stop_event.is_set():
                        try:
                            block = q.get(timeout=0.5)
                            wf.writeframes(int16_to_bytes(block))
                        except queue.Empty:
                            pass

                print("Recording finished.")
        except KeyboardInterrupt:
            print("\nRecording interrupted by user (KeyboardInterrupt).")
        except Exception as e:
            print(f"Error while recording: {e}", file=sys.stderr)

def main():
    parser = argparse.ArgumentParser(description="Record short notes to WAV using sounddevice.")
    parser.add_argument("--duration", "-d", type=float, default=None,
                        help="Duration in seconds to record. If omitted, records until Enter is pressed.")
    parser.add_argument("--out", "-o", type=str, default=None,
                        help="Output filename. If omitted, a timestamped file is created in ./notes/")
    parser.add_argument("--samplerate", type=int, default=SAMPLE_RATE,
                        help=f"Sample rate (default {SAMPLE_RATE}).")
    parser.add_argument("--channels", type=int, default=CHANNELS,
                        help=f"Number of channels (default {CHANNELS}).")
    args = parser.parse_args()

    folder = ensure_notes_folder("notes")
    out_fn = args.out if args.out else make_filename(folder=folder)
    # Ensure extension .wav
    if not out_fn.lower().endswith(".wav"):
        out_fn += ".wav"

    print(f"Output file: {out_fn}")
    print(f"Sample rate: {args.samplerate}, Channels: {args.channels}")

    record_stream_to_wav(out_fn, duration=args.duration,
                         samplerate=args.samplerate, channels=args.channels)
    
if __name__ == "__main__":
    main()
