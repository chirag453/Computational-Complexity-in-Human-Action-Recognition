#!/usr/bin/env python3
"""Multi-stream surveillance SLA evaluation on UCF-Crime validation subset.

Usage:
  python ucf_crime_multistream_eval.py --model r3d_18 --precision int8 \
    --streams 1,2,3,4,5,6 --videos ucf_list.txt --out sla_summary.csv
"""
import argparse, csv, queue, subprocess, threading, time
import numpy as np
import torch


def launch_ffmpeg(path, fps=30, size=112):
    return subprocess.Popen([
        "ffmpeg", "-loglevel", "error", "-i", path,
        "-vf", f"fps={fps},scale={size}:{size}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    ], stdout=subprocess.PIPE)


def evaluate_stream(model, path, stream_id, device="cuda", duration_s=10):
    proc = launch_ffmpeg(path)
    frame_bytes = 112 * 112 * 3
    lats, decisions, buf = [], [], []
    t_start = time.perf_counter()
    try:
        while time.perf_counter() - t_start < duration_s:
            raw = proc.stdout.read(frame_bytes)
            if not raw:
                break
            frame = np.frombuffer(raw, np.uint8).reshape(112, 112, 3)
            buf.append(frame)
            if len(buf) == 16:
                x = torch.from_numpy(np.stack(buf)).permute(3, 0, 1, 2).float().unsqueeze(0) / 255.0
                x = x.to(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    y = model(x)
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1e3)
                decisions.append(int(y.argmax(1).item()))
                buf = []
    finally:
        proc.terminate()
        proc.wait()
    return lats, decisions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--precision", required=True, choices=["fp16", "int8"])
    ap.add_argument("--streams", required=True)
    ap.add_argument("--videos", required=True, help="file with one video path per line")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torchvision.models.video as vm
    m = getattr(vm, args.model)(pretrained=False).eval().cuda()
    if args.precision == "fp16":
        m = m.half()

    with open(args.videos) as f:
        paths = [ln.strip() for ln in f if ln.strip()]

    results = []
    for n_streams in [int(s) for s in args.streams.split(",")]:
        q = queue.Queue()

        def worker(path, sid):
            lats, dec = evaluate_stream(m, path, sid)
            q.put((sid, lats, dec))

        threads = [threading.Thread(target=worker, args=(paths[i % len(paths)], i))
                   for i in range(n_streams)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        all_lat = []
        while not q.empty():
            _, lats, _ = q.get()
            all_lat.extend(lats)

        results.append(dict(
            n_streams=n_streams,
            p50_ms=float(np.median(all_lat)) if all_lat else None,
            p95_ms=float(np.percentile(all_lat, 95)) if all_lat else None,
            sla_achieved=bool(np.percentile(all_lat, 95) <= 100) if all_lat else False,
        ))

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    main()