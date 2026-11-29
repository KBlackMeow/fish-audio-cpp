#!/usr/bin/env python3
"""Pass-through proxy that records the audio fish-server sends to a client.

    python scripts/record_proxy.py                 # listens on 8081, forwards to 8080
    python scripts/record_proxy.py --host 0.0.0.0  # for clients on other machines

Point the client at the proxy port. Every TTS response is saved to
output/recorded/ as <time>-<n>.wav (the audio) and <time>-<n>.json (request
parameters and chunk timing). Standard library only.
"""
import argparse
import array
import base64
import hashlib
import http.client
import io
import itertools
import json
import math
import os
import sys
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SAMPLE_RATE = 44100
HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "server", "date"}
counter = itertools.count(1)


def summarize_request(body):
    """Request parameters without the reference audio itself."""
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return {"non_json_body_bytes": len(body)}

    def shorten(value):
        if isinstance(value, dict):
            return {k: shorten(v) for k, v in value.items()}
        if isinstance(value, list):
            return [shorten(v) for v in value]
        if isinstance(value, str) and len(value) > 2000:
            digest = hashlib.sha256(value.encode()).hexdigest()[:16]
            return f"<{len(value)} characters, sha256 {digest}>"
        return value

    return shorten(data)


def write_wav(path, pcm16):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm16)


def float_to_pcm16(raw):
    """f32le bytes -> s16le bytes, plus the number of NaN/Inf samples."""
    samples = array.array("f", raw[: len(raw) // 4 * 4])
    bad = 0
    out = array.array("h", bytes(2 * len(samples)))
    for i, v in enumerate(samples):
        if not math.isfinite(v):
            bad += 1
            continue
        out[i] = int(max(-1.0, min(1.0, v)) * 32767)
    return out.tobytes(), bad


class Recorder:
    """Collects the audio of one response, whatever form it takes."""

    def __init__(self):
        self.float_audio = bytearray()
        self.chunks = []
        self.pending = b""
        self.errors = []

    def sse_line(self, line, elapsed):
        if not line.startswith(b"data:"):
            return
        try:
            event = json.loads(line[5:])
        except ValueError:
            self.errors.append("unparseable SSE line")
            return
        if event.get("type") == "audio":
            raw = base64.b64decode(event["data"])
            self.float_audio += raw
            self.chunks.append({"at_s": round(elapsed, 3), "samples": len(raw) // 4})
        elif event.get("type") == "error":
            self.errors.append(event.get("message"))

    def playback_gaps(self):
        """Gaps a player would have that starts with the first chunk."""
        gaps, runs_out = [], None
        for chunk in self.chunks:
            if runs_out is None:
                runs_out = chunk["at_s"]
            if chunk["at_s"] > runs_out + 0.001:
                gaps.append({"at_s": chunk["at_s"], "gap_s": round(chunk["at_s"] - runs_out, 3)})
                runs_out = chunk["at_s"]
            runs_out += chunk["samples"] / SAMPLE_RATE
        return gaps


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    target = ("127.0.0.1", 8080)
    out_dir = "output/recorded"

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.forward()

    def do_POST(self):
        self.forward()

    def do_OPTIONS(self):
        self.forward()

    def forward(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "connection")}
        start = time.perf_counter()
        upstream = http.client.HTTPConnection(*self.target, timeout=600)
        try:
            upstream.request(self.command, self.path, body=body, headers=headers)
            response = upstream.getresponse()
        except OSError as error:
            self.send_error(502, f"cannot reach fish-server: {error}")
            return

        content_type = response.getheader("Content-Type", "")
        self.send_response(response.status)
        for key, value in response.getheaders():
            if key.lower() not in HOP_BY_HOP:
                self.send_header(key, value)
        self.send_header("Connection", "close")
        self.close_connection = True
        streaming = "event-stream" in content_type or response.getheader("Content-Length") is None
        recorder = Recorder()
        received = bytearray()
        client_gone = False
        try:
            if not streaming:
                received += response.read()
                try:
                    self.send_header("Content-Length", str(len(received)))
                    self.end_headers()
                    self.wfile.write(received)
                except OSError:
                    client_gone = True
            else:
                self.end_headers()
                while True:
                    piece = response.read1(65536)
                    if not piece:
                        break
                    elapsed = time.perf_counter() - start
                    received += piece
                    if "event-stream" in content_type:
                        *lines, recorder.pending = (recorder.pending + piece).split(b"\n")
                        for line in lines:
                            recorder.sse_line(line, elapsed)
                    else:
                        recorder.chunks.append({"at_s": round(elapsed, 3), "samples": len(piece) // 2})
                    if not client_gone:
                        try:
                            self.wfile.write(piece)
                            self.wfile.flush()
                        except OSError:
                            client_gone = True
        finally:
            upstream.close()
        if self.command == "POST":
            self.save(body, bytes(received), content_type, recorder, client_gone,
                      time.perf_counter() - start)

    def save(self, body, received, content_type, recorder, client_gone, seconds):
        pcm16, bad = None, 0
        if "event-stream" in content_type:
            pcm16, bad = float_to_pcm16(bytes(recorder.float_audio))
        elif received[:4] == b"RIFF":
            with wave.open(io.BytesIO(received)) as w:
                pcm16 = w.readframes(w.getnframes())
        elif "application/json" in content_type:
            data = json.loads(received)
            if "audio" in data:
                audio = base64.b64decode(data["audio"])
                if audio[:4] == b"RIFF":
                    with wave.open(io.BytesIO(audio)) as w:
                        pcm16 = w.readframes(w.getnframes())
                else:
                    pcm16, bad = float_to_pcm16(audio)
            else:
                recorder.errors.append(data.get("error"))
        else:
            pcm16 = received[: len(received) // 2 * 2]  # raw s16le

        name = f"{time.strftime('%H%M%S')}-{next(counter):03d}"
        os.makedirs(self.out_dir, exist_ok=True)
        ignore = os.path.join(self.out_dir, ".gitignore")
        if not os.path.exists(ignore):  # recordings never belong in git
            with open(ignore, "w", encoding="ascii") as f:
                f.write("*\n")
        if pcm16:
            write_wav(os.path.join(self.out_dir, name + ".wav"), pcm16)
        gaps = recorder.playback_gaps() if "event-stream" in content_type else []
        meta = {
            "path": self.path,
            "request": summarize_request(body),
            "response_type": content_type,
            "seconds": round(seconds, 3),
            "audio_seconds": round(len(pcm16 or b"") / 2 / SAMPLE_RATE, 3),
            "non_finite_samples": bad,
            "chunks": recorder.chunks,
            "playback_gaps": gaps,
            "client_disconnected": client_gone,
            "errors": recorder.errors,
        }
        with open(os.path.join(self.out_dir, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        text = str(meta["request"].get("text", ""))[:30]
        print(f"{name}  {self.path:24s} {meta['audio_seconds']:6.2f}s  gaps={len(gaps)}"
              f"{'  CLIENT DISCONNECTED' if client_gone else ''}  {text}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=8081, help="port to listen on")
    parser.add_argument("--target-host", default="127.0.0.1")
    parser.add_argument("--target-port", type=int, default=8080)
    parser.add_argument("--out", default="output/recorded")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    Handler.target = (args.target_host, args.target_port)
    Handler.out_dir = args.out
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"recording proxy on {args.host}:{args.port} -> {args.target_host}:{args.target_port}, "
          f"saving to {args.out}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
