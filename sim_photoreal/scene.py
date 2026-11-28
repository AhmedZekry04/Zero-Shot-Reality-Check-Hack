"""Appearance-only copy of a reset competition model and its Filament renderer."""

from copy import copy

import mujoco
import numpy as np
from mujoco import mjrf


def build_scene(env, surfaces, finish="stainless_steel", randomize=None):
    """Keep every body, mesh, collider, and camera in the reset model unchanged."""
    model = copy(env.model)
    rng = np.random.default_rng(randomize) if randomize is not None else None
    for name in env._parts:
        material = model.material(f"mat_{name}").id
        surface = surfaces[finish if rng is None else rng.choice(tuple(surfaces))]
        model.mat_rgba[material, :3] = surface.rgb
        model.mat_metallic[material] = surface.metallic
        model.mat_roughness[material] = np.clip(
            surface.roughness + (0 if rng is None else rng.uniform(-0.12, 0.12)), 0.12, 0.88,
        )

    for name, roughness in (("mat_fixture_body", 0.66), ("mat_fixture_text", 0.72), ("table_mat", 0.48)):
        material = model.material(name).id
        model.mat_metallic[material] = 0.0
        model.mat_roughness[material] = roughness
    if rng is not None:
        for name in ("mat_fixture_body", "table_mat"):
            material = model.material(name).id
            model.mat_rgba[material, :3] *= rng.uniform(0.78, 1.0, 3)

    # Reuse the room's existing geometry, calibrated table texture, and environment cube map.
    # Use a spare room light for IBL, leaving the selected room and its fill in place.
    inactive = np.flatnonzero(~model.light_active)
    if len(inactive):
        image = inactive[0]
        model.light_intensity[model.light_active] = 42000.0
        model.light_intensity[0] = 96000.0
        model.light_bulbradius[0] = 0.08
        model.light_type[image] = mujoco.mjtLightType.mjLIGHT_IMAGE
        model.light_texid[image] = model.texture("sky").id
        model.light_active[image] = True
        model.light_intensity[image] = 65000.0
        model.light_castshadow[image] = False
        if rng is not None:
            model.light_intensity[:] *= rng.uniform(0.7, 1.28, model.nlight)
            model.light_diffuse[0] *= rng.uniform(0.80, 1.0, 3)
    return model


def create_context(device):
    from mujoco.studio import window  # noqa: F401 (registers native resource providers)

    return mjrf.Context(mjrf.ContextConfig(
        graphics_api=(mjrf.GraphicsApi.GRAPHICS_API_OPENGL if device == "cpu"
                      else mjrf.GraphicsApi.GRAPHICS_API_VULKAN),
        software_rendering=device == "cpu",
    ))


class CameraRenderer:
    def __init__(self, context, model, cameras):
        self.context, self.model = context, model
        self.scene = context.create_scene(mjrf.SceneParams())
        self.scene.configure_from_model(model)
        self.scene.set_msaa(4)
        self.resources = mjrf.ModelResources(context, model)
        self.lights = mjrf.ModelLights(self.scene, self.resources)
        self.geoms = mjrf.ModelRenderables(self.scene, self.resources)
        self.geoms.set_options(mujoco.MjvOption())
        self.camera_scene = mujoco.MjvScene(model, maxgeom=0)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.buffers, self.targets, self.reads = {}, {}, {}
        for cam in cameras:
            pixels = np.empty((cam.height, cam.width, 3), dtype=np.uint8)
            target = context.create_render_target(mjrf.RenderTargetConfig(
                color_format=mjrf.PixelFormat.PIXEL_FORMAT_RGB8,
            ))
            target.resize(cam.width, cam.height)
            read = mjrf.ReadRequest(target=target)
            read.set_buffer(pixels)
            self.buffers[cam.name] = pixels
            self.targets[cam.name] = target
            self.reads[cam.name] = read

    def render(self, data):
        self.lights.update(data)
        self.geoms.update(data)
        for name, buffer in self.buffers.items():
            self.camera.fixedcamid = self.model.camera(name).id
            mujoco.mjv_updateCamera(self.model, data, self.camera, self.camera_scene)
            view = mujoco.mjv_averageCamera(*self.camera_scene.camera)
            camera = mjrf.Camera(
                pos=view.pos, forward=view.forward, up=view.up,
                frustum_bottom=view.frustum_bottom, frustum_top=view.frustum_top,
                frustum_near=view.frustum_near, frustum_far=view.frustum_far,
                frustum_center=view.frustum_center, frustum_width=view.frustum_width, orthographic=view.orthographic,
            )
            request = mjrf.RenderRequest(scene=self.scene, camera=camera, target=self.targets[name],
                                         viewport=mjrf.Rect(width=buffer.shape[1], height=buffer.shape[0]))
            self.context.wait_for_frame(self.context.render([request], [self.reads[name]]))
        return self.buffers
