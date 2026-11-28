"""Record expert state, replay it without physics, and export BC image shards."""

import argparse
import io
from pathlib import Path
import subprocess
from time import perf_counter

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from rc_engine.tasks import builtin_catalog
from tools.expert import CAMS, IMG_H, IMG_W, EpisodeDone, Expert, parse_range

from .assets import FINISHES, fetch, surfaces
from .scene import CameraRenderer, build_scene, create_context


STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def capture(model, data):
    state = np.empty(mujoco.mj_stateSize(model, STATE))
    mujoco.mj_getState(model, data, state, STATE)
    return state


def restore(model, data, state):
    mujoco.mj_setState(model, data, state, STATE)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)


def camera_signature(model):
    return np.concatenate([getattr(model, field).ravel() for field in (
        "cam_pos", "cam_quat", "cam_fovy", "cam_intrinsic", "cam_sensorsize", "cam_resolution",
    )])


class StateExpert(Expert):
    def __init__(self, task, noise, limit):
        super().__init__(task, noise, record=False, debug=False)
        self.env.render = False
        self.limit = limit

    def fk(self, q):
        if self.m is not self.env.model:
            self.m, self.tip = self.env.model, self.env.tip
            self.ikd = mujoco.MjData(self.m)
            self.jacp = np.zeros((3, self.m.nv))
            self.jacr = np.zeros_like(self.jacp)
        return super().fk(q)

    def step(self, dq, grip, noisy):
        self.states.append(capture(self.env.model, self.env.data))
        self.props.append(np.r_[self.raw.joint_pos, self.raw.gripper])
        self.acts.append(np.r_[dq, grip])
        super().step(dq, grip, noisy)
        if self.limit is not None and self.steps >= self.limit:
            raise EpisodeDone

    def record_seed(self, seed):
        self.states, self.props, self.acts = [], [], []
        result = self.run(seed)
        return dict(
            version=1, task=self.env.task_def.task_id, seed=seed,
            result=result, instr=self.instruction,
            states=np.asarray(self.states), props=np.asarray(self.props, dtype=np.float32),
            acts=np.asarray(self.acts, dtype=np.float32),
            goal=capture(self.env.model, self.env._goal_data), cameras=camera_signature(self.env.model),
        )


def reset_for_replay(rollout):
    env = builtin_catalog().make(str(rollout["task"]))
    env.render = False
    env.configure_episode("three_view", 1200, None)
    env.reset(int(rollout["seed"]), {"profile": "public"})
    if int(rollout["version"]) != 1 or not (
        np.array_equal(rollout["states"][0], capture(env.model, env.data))
        and np.array_equal(rollout["goal"], capture(env.model, env._goal_data))
        and np.array_equal(rollout["cameras"], camera_signature(env.model))
    ):
        raise ValueError("Rollout disagrees with the reset scene; check the engine revision and camera settings")
    return env


def bc_frame(rgb):
    channels = []
    for name in CAMS:
        stream = io.BytesIO()
        Image.fromarray(rgb[name]).save(stream, format="JPEG", quality=90)
        stream.seek(0)
        with Image.open(stream) as img:
            channels.append(np.asarray(img.convert("RGB").resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)))
    return np.concatenate(channels, axis=2)


def render_rollout(rollout, context, palette, finish, randomize, goal_views, comparison=None):
    env = reset_for_replay(rollout)
    model = build_scene(env, palette, finish, randomize)
    data = mujoco.MjData(model)
    renderer = CameraRenderer(context, model, env.spec.cameras)
    states = rollout["states"]
    seed = int(rollout["seed"])
    images = np.empty((len(states), IMG_H, IMG_W, 3 * len(CAMS)), dtype=np.uint8)
    render_seconds = 0.0
    for i, state in enumerate(states):
        restore(model, data, state)
        start = perf_counter()
        rgb = renderer.render(data)
        render_seconds += perf_counter() - start
        images[i] = bc_frame(rgb)
        if comparison is not None and i == comparison.step:
            write_comparison(env, state, rgb, comparison)
    result = dict(imgs=images, props=rollout["props"], acts=rollout["acts"],
                  eps=np.full(len(states), seed), instr=np.full(len(states), str(rollout["instr"])))
    if goal_views:
        restore(model, data, rollout["goal"])
        result.update(goals=bc_frame(renderer.render(data))[None, ...], goal_eps=np.asarray([seed]))
    print(f"{rollout['task']} seed={seed}: {len(states) * len(CAMS)} frames in {render_seconds:.2f}s "
          f"({len(states) * len(CAMS) / render_seconds:.2f} frames/s, exclusive of capture/encoding)",
          flush=True)
    return result


def real_frame(root, camera, file_index, seconds):
    video = root / "videos" / f"observation.images.{camera}" / "chunk-000" / f"file-{file_index:03d}.mp4"
    png = subprocess.check_output(
        ["ffmpeg", "-loglevel", "error", "-ss", str(seconds), "-i", str(video),
         "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-threads", "1", "-"],
    )
    with Image.open(io.BytesIO(png)) as img:
        return img.convert("RGB")


def write_comparison(env, state, photo, args):
    restore(env.model, env.data, state)
    columns = ["Judged (classic OpenGL)", "Appearance variant (Filament)"]
    if args.real_root is not None:
        columns.append("Real · w3joe/reality-check-dataset")
    w, h, header = 480, 270, 25
    panel = Image.new("RGB", (w * len(columns), len(CAMS) * (h + header)), "#20242a")
    draw = ImageDraw.Draw(panel)
    for row, name in enumerate(CAMS):
        cam = next(cam for cam in env.spec.cameras if cam.name == name)
        images = [Image.fromarray(env._grab(env.data, name, (cam.width, cam.height))), Image.fromarray(photo[name])]
        if args.real_root is not None:
            images.append(real_frame(args.real_root, name, args.real_file, args.real_time))
        for col, (image, title) in enumerate(zip(images, columns, strict=True)):
            x, y = col * w, row * (h + header)
            draw.text((x + 8, y + 5), f"{title}  |  {name}", fill="white")
            panel.paste(image.resize((w, h), Image.Resampling.LANCZOS), (x, y + header))
    panel.save(args.comparison, quality=88, optimize=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("assets", help="download the pinned SimReady surface definitions")
    download.add_argument("--assets", type=Path, required=True)
    record = commands.add_parser("record", help="run expert with judged physics and record integration state")
    record.add_argument("--task", required=True)
    record.add_argument("--seeds", type=parse_range, required=True)
    record.add_argument("--noise", type=float, default=0.0)
    record.add_argument("--max-steps", type=int)
    record.add_argument("--keep-all", action="store_true", help="also save failed rollouts, for inspection only")
    record.add_argument("--out", type=Path, required=True)
    render = commands.add_parser("render", help="render one or more saved rollouts into BC shards")
    render.add_argument("rollouts", type=Path, nargs="+")
    render.add_argument("--assets", type=Path, required=True)
    render.add_argument("--out", type=Path, required=True)
    render.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    render.add_argument("--finish", choices=FINISHES, default=FINISHES[0])
    render.add_argument("--randomize", type=int, metavar="SEED", help="randomize appearance only, per episode")
    render.add_argument("--goal-views", action="store_true")
    render.add_argument("--comparison", type=Path)
    render.add_argument("--step", type=int, default=0, help="rollout step for comparison")
    render.add_argument("--real-root", type=Path, help="local LeRobot dataset, used only in the comparison")
    render.add_argument("--real-file", type=int, default=0)
    render.add_argument("--real-time", type=float, default=0.0, help="seconds within the selected video file")
    args = parser.parse_args()
    if args.command == "assets":
        fetch(args.assets)
        return
    if args.command == "record":
        if args.max_steps is not None and args.max_steps <= 0:
            parser.error("--max-steps must be positive")
        args.out.mkdir(parents=True, exist_ok=True)
        expert = StateExpert(args.task, args.noise, args.max_steps)
        for seed in args.seeds:
            data = expert.record_seed(seed)
            print(f"{args.task} seed={seed}: {data['result']} ({len(data['states'])} steps)", flush=True)
            if len(data["states"]) and (data["result"] == "success" or args.keep_all):
                np.savez_compressed(args.out / f"{args.task}-{seed}.npz", **data)
        return
    if args.comparison and len(args.rollouts) != 1:
        parser.error("--comparison requires exactly one rollout")
    out = args.out.resolve()
    targets = set()
    for path in args.rollouts:
        if out in (path.parent.resolve(), path.resolve().parent):
            parser.error(f"render output directory must differ from the rollout directory: {path}")
        target = out / f"{path.stem}.npz"
        if target in targets:
            parser.error(f"multiple rollouts would write the same output: {target}")
        if target.exists() or target.is_symlink():
            parser.error(f"render output already exists: {target}")
        targets.add(target)
    out.mkdir(parents=True, exist_ok=True)
    palette = surfaces(args.assets)
    context = create_context(args.device)
    info = mujoco.MjrRendererInfo()
    context.get_renderer_info(info)
    print(f"Filament backend={info.backend}, renderer={info.renderer}", flush=True)
    for path in args.rollouts:
        with np.load(path, allow_pickle=False) as data:
            rollout = dict(data)
        if args.comparison and not 0 <= args.step < len(rollout["states"]):
            parser.error("--step is outside the rollout")
        seed = None if args.randomize is None else np.random.SeedSequence([args.randomize, int(rollout["seed"])])
        batch = render_rollout(rollout, context, palette, args.finish, seed, args.goal_views,
                               args if args.comparison else None)
        target = out / f"{path.stem}.npz"
        try:
            stream = target.open("xb")
        except FileExistsError:
            parser.error(f"render output already exists: {target}")
        try:
            with stream:
                np.savez(stream, **batch)
        except BaseException as error:
            try:
                target.unlink(missing_ok=True)
            except OSError as cleanup_error:
                error.add_note(f"Could not remove partial render output {target}: {cleanup_error}")
            raise


if __name__ == "__main__":
    cli()
