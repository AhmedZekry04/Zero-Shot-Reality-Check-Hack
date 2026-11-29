"""Record camera observations from a strict Pack-2 replay; not imported by the policy."""
import argparse
import base64
import io
import json
import os
import time
from importlib import import_module
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont
from rc_engine.episode import EpisodeManager
from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog


ROOT = Path(__file__).resolve().parents[1]


def camera_panel(state, title):
    obs = state["observation"]
    canvas = Image.new("RGB", (960, 360), "#101d28")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=15)
    draw.text((12, 5), title, font=font, fill="white")
    draw.text((12, 32), obs["instruction"], font=small, fill="#acdfcb")
    for i, (key, label) in enumerate((("left", "Left camera"), ("wrist", "Wrist camera"))):
        with Image.open(io.BytesIO(base64.b64decode(obs["images"][key]))) as view:
            canvas.paste(view.resize((480, 270), Image.Resampling.LANCZOS), (480*i, 58))
        draw.text((12+480*i, 335), label, font=small, fill="white")
    draw.text((690, 335), f"Step {state['step']}  |  {state['step']/20:.1f} sim s",
              font=small, fill="white")
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["pf_fasteners_0", "pf_fasteners_1"])
    parser.add_argument("output", type=Path, help="New .mp4 path; JSON metadata is written beside it")
    parser.add_argument("--seed", type=int, default=33272)
    args = parser.parse_args()
    metadata = args.output.with_suffix(".json")
    if args.output.suffix != ".mp4" or args.output.exists() or metadata.exists():
        parser.error("use a new .mp4 path and metadata name")
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        parser.error("set RC_SAFETY_STOP=enforce")
    module, cls = json.loads((ROOT/"manifest.json").read_text())["entry_point"].split(":")
    policy = getattr(import_module(module), cls)()
    policy.load()
    catalog = builtin_catalog()
    load_packs(ROOT/"docs/demos/packs", catalog)
    env = catalog.make(args.task)
    manager = EpisodeManager({args.task: env}, jpeg_quality=90)
    state = manager.reset({"task_id": args.task, "seed": args.seed, "max_steps": 1200})
    initial_hash = env.state_hash()
    title = f"Guarded v22.3    /    simulated assembly    /    seed {args.seed}"
    act_seconds = 0.
    with av.open(str(args.output), "w", options={"movflags": "+faststart"}) as video:
        stream = video.add_stream("libx264", rate=20)
        stream.width, stream.height = 960, 360
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "23", "preset": "veryfast"}

        def emit(image, count):
            for _ in range(count):
                for packet in stream.encode(av.VideoFrame.from_image(image)):
                    video.mux(packet)

        while not state["done"]:
            step = state["step"]
            eid = state["episode_id"]
            frame = camera_panel(state, title)
            start = time.perf_counter()
            action = policy.act(dict(state["observation"], step=step, episode_id=eid))
            act_seconds += time.perf_counter() - start
            if act_seconds >= 90:
                break
            state = manager.step({"episode_id": eid, "step": step, "action": action})
            emit(frame, state["step"]-step)
        end = ("success" if state.get("success") else "protective stop" if
               state.get("info", {}).get("protective_stop") else
               "action budget" if act_seconds >= 90 else "step limit")
        emit(camera_panel(state, f"{title}    /    {end.upper()}"), 30)
        for packet in stream.encode():
            video.mux(packet)
    result = dict(task=args.task, seed=args.seed, initial_state=initial_hash,
                  instruction=state["observation"]["instruction"], entry_point=f"{module}:{cls}",
                  steps=state["step"], end=end, score=state.get("score"), act_seconds=act_seconds,
                  safety="enforce", peaks=state.get("info", {}).get("safety_peaks"))
    metadata.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
