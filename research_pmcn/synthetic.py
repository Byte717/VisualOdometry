"""Independent procedural plane, camera and material interventions."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .geometry import plane_depth, rays, resize_camera

SIZE = 256
WAVELENGTHS = (.02, .10)
PANELS = ('seen', 'new_camera', 'slant', 'distance', 'unfamiliar', 'misleading',
          'focal_wrong', 'principal_wrong', 'resize', 'lowpass_resize', 'geometry_wrong')


@dataclass(frozen=True)
class Scene:
    wavelength: float
    distance: float
    slant: float
    azimuth: float
    angle: float
    phase: tuple
    colour: tuple
    camera: np.ndarray
    material: int
    seed: int


def scene(rng, seed, shifted=False):
    material = int(rng.integers(2))
    wavelengths = WAVELENGTHS
    fx = rng.uniform(390, 490) if shifted else rng.uniform(230, 365)
    fy = fx * rng.uniform(.84, 1.15)
    cx, cy = SIZE / 2 + rng.uniform(-23, 23, 2)
    tint = np.array(((135, 105, 79), (82, 111, 140))[material])
    return Scene(wavelengths[material] * np.exp(rng.normal(0, .02)), rng.uniform(.48, 1.65),
                 rng.uniform(0, 24), float(rng.uniform(-np.pi, np.pi)),
                 float(rng.uniform(-np.pi, np.pi)), tuple(rng.uniform(-np.pi, np.pi, 2)),
                 tuple(tint + rng.normal(0, 10, 3)),
                 np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]), material, seed)


def plane(scene):
    tilt, angle = np.deg2rad(scene.slant), scene.azimuth
    normal = np.array([np.sin(tilt) * np.cos(angle), np.sin(tilt) * np.sin(angle), np.cos(tilt)])
    tangent = np.array([np.cos(tilt) * np.cos(angle), np.cos(tilt) * np.sin(angle), -np.sin(tilt)])
    bitangent = np.cross(normal, tangent)
    a, b = np.cos(scene.angle), np.sin(scene.angle)
    return normal, a * tangent + b * bitangent, -b * tangent + a * bitangent


def render(scene, texture='nominal'):
    y, x = np.mgrid[:SIZE, :SIZE]
    px = np.stack((x, y), axis=-1)
    normal, u, v = plane(scene)
    depth = plane_depth(px, scene.camera, normal, scene.distance * normal[2])
    points = rays(px, scene.camera) * depth[..., None]
    points[..., 2] -= scene.distance
    coordinates = points / scene.wavelength
    rows = 2 * np.pi * (coordinates @ u) + scene.phase[0]
    cols = 2 * np.pi * (coordinates @ v) + scene.phase[1]
    if texture == 'unfamiliar':
        carrier = 43 * np.cos(rows + .85 * np.sin(cols)) + 17 * np.cos(1.7 * cols)
        colour = (107, 126, 103)
    elif texture == 'scale_free':
        rng = np.random.default_rng(scene.seed)
        white = np.fft.rfft2(rng.normal(size=(SIZE, SIZE)))
        fy = np.fft.fftfreq(SIZE)[:, None]
        fx = np.fft.rfftfreq(SIZE)[None, :]
        angular = np.fft.irfft2(white / np.maximum(.002, np.hypot(fy, fx)) ** .87, s=(SIZE, SIZE),
                               axes=(-2, -1))
        carrier = 30 * angular / angular.std()
        colour = scene.colour
    else:
        carrier = 48 * np.cos(rows) + 13 * np.cos(cols)
        colour = scene.colour
    rgb = np.asarray(colour)[None, None, :] + carrier[..., None]
    return np.clip(rgb, 0, 255).round().astype(np.uint8), depth.astype(np.float32), scene.camera.copy()


def intervene(original, panel, seed):
    rng = np.random.default_rng(seed)
    if panel == 'new_camera':
        # Keep material, geometry and phase. Change just the camera.
        original = replace(original, camera=scene(rng, seed, shifted=True).camera)
    if panel == 'slant':
        original = replace(original, slant=rng.uniform(42, 54))
    if panel == 'distance':
        original = replace(original, distance=original.distance * 1.55)
    if panel == 'misleading':
        original = replace(original, wavelength=original.wavelength * 1.8)
    rgb, gt, camera = render(original, panel)
    given_shape = gt.copy()
    if panel == 'focal_wrong':
        camera[:2, :2] *= 1.28
    if panel == 'principal_wrong':
        camera[:2, 2] += [39, -26]
    if panel in ('resize', 'lowpass_resize'):
        offset = 24 if panel == 'resize' else 0
        end = SIZE - offset
        target = SIZE if panel == 'resize' else 160
        rgb = cv2.resize(rgb[offset:end, offset:end], (target, target),
                         interpolation=cv2.INTER_LINEAR if offset else cv2.INTER_AREA)
        camera = resize_camera(camera, (target / (end - offset),) * 2, (offset, offset))
        y, x = np.mgrid[:target, :target]
        normal, _, _ = plane(original)
        gt = plane_depth(np.stack((x, y), axis=-1), camera, normal,
                         original.distance * normal[2]).astype(np.float32)
        given_shape = gt.copy()
    if panel == 'geometry_wrong':
        # Scale-free shape error, no label-derived metric scale retained.
        given_shape = np.exp(np.log(given_shape) * .55).astype(np.float32)
    return rgb, gt, camera, given_shape


def physical_operator_audit():
    from .features import spectrum
    from .geometry import frequency, plane_metric, inverse_depth_plane

    records = []
    # Distances and inclinations vary with fixed observed texture bands.
    for slant in (0., 20., 40., 55.):
        for fx in (190., 315., 470.):
            for wavelength in (.025, .065, .095):
                camera = np.array([[fx, 0, 128], [0, fx * .91, 128], [0, 0, 1.]])
                s = Scene(wavelength, 1.18, slant, .77, 0., (.2, 1.5), (120, 120, 120), camera, 0, 4)
                rgb, _, _ = render(s)
                q, tangent, _ = plane(s)
                inv = inverse_depth_plane([128, 128], camera, q, s.distance * q[2])
                g = plane_metric([128, 128], np.r_[inv @ [128., 128., 1.], inv[:2]], camera)
                # Analytic image-frequency covector derived from the local surface phase.
                from .geometry import jacobian
                z = 1 / (inv @ [128., 128., 1.])
                j = jacobian([128, 128], z, -inv[:2] * z ** 2, camera)
                expected = j.T @ tangent / wavelength
                def value(offset):
                    return unproject_local(offset, camera, q, s.distance * q[2]) @ tangent / wavelength
                numeric = np.array([(value(np.array([128, 128]) + d) -
                                     value(np.array([128, 128]) - d)) / .001
                                    for d in np.eye(2) * .0005])
                ratio = float(frequency(numeric, g) * wavelength)
                # Estimate the strongest discrete Fourier peak, with 4x zero padding.
                patch = rgb[96:160, 96:160]
                grey = patch[:, :, 0].astype(float)
                grey -= grey.mean()
                window = np.hanning(64)
                ps = np.abs(np.fft.rfft2(grey * window[:, None] * window[None], s=(256, 256),
                                         axes=(-2, -1)))
                fy = np.fft.fftfreq(256)[:, None]
                fx_grid = np.fft.rfftfreq(256)[None]
                ps[np.hypot(fy, fx_grid) < 1.4 / 64] = 0
                yy, xx = np.unravel_index(ps.argmax(), ps.shape)
                wave = np.array([fx_grid[0, xx], fy[yy, 0]])
                estimate = float(frequency(wave, g) * wavelength)
                records.append(dict(slant=slant, fx=fx, wavelength=wavelength,
                                    analytic_relative_error=abs(ratio - 1),
                                    fft_relative_error=abs(estimate - 1),
                                    projected_frequency=float(np.linalg.norm(expected))))
    return records


def unproject_local(pixel, camera, normal, offset):
    ray = rays(pixel, camera)
    return ray * (offset / (ray @ normal))
