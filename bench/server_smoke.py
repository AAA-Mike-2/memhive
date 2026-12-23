import json, time, sys, urllib.request

base = "http://127.0.0.1:7860"
body = {"prompt": sys.argv[1] if len(sys.argv) > 1 else "Once upon a time, a little girl named Mia",
        "max_new": 120, "temperature": 0.8, "top_k": 50, "top_p": 0.95, "seed": 0}
req = urllib.request.Request(base + "/api/generate", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time()
text = ""
n = 0
with urllib.request.urlopen(req, timeout=120) as r:
    for raw in r:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data: "):
            continue
        ev = json.loads(line[6:])
        if "token" in ev:
            text += ev["token"]
            n += 1
            if n <= 5:
                print(f"  first token chunk {n} at {time.time()-t0:.2f}s: {ev['token']!r}")
        elif ev.get("done"):
            print(f"done: {ev['n_new']} tokens in {ev['elapsed_s']:.2f}s = {ev['tok_s']:.1f} tok/s")
        elif ev.get("error"):
            print("error:", ev["error"])
print("--- text ---")
print(text)
print(f"wall {time.time()-t0:.2f}s, chunks {n}")
