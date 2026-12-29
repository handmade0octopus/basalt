"""Two pairs of synthetic PNGs for the dynamic vision test. No model or network dependency."""
import base64
import hashlib
import struct
import zlib


def pictures(repeat=False):
    # Change the dimensions for the second pair so cached embeddings cannot answer it.
    width, height = (320, 288) if repeat else (384, 256)
    colors = (b"\xff\x00\x00", b"\x00\x00\xff")

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    for i, expected in enumerate(("red", "blue")):
        scan = b"\0" + colors[i]*(width//2) + colors[1-i]*(width//2)
        header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
               + chunk(b"IDAT", zlib.compress(scan * height)) + chunk(b"IEND", b""))
        url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        parts = [dict(type="image_url", image_url=dict(url=url)),
                 dict(type="text", text="What is the color on the left half? One word only.")]
        yield [dict(role="user", content=parts)], expected, hashlib.sha256(png).hexdigest()


def check(complete, repeat=False):
    """complete(messages) returns a chat completion with temperature 0, reasoning off, 32-token cap."""
    answers = []
    for messages, expected, pin in pictures(repeat):
        reply = complete(messages)
        answer = (reply["choices"][0]["message"].get("content") or "").strip().lower().strip(".")
        answers.append(dict(correct=answer == expected, input=reply["usage"]["prompt_tokens"], image=pin))
    return answers
