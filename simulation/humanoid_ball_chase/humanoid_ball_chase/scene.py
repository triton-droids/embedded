"""Optional MuJoCo scene: D435 revision L visuals and a physical football.

CAD is in mm with +Y toward the lenses. This robot's toes face +Y.
The pitch axis starts 30 degrees down; both axes use simulated servos.
Masses, optical centre, field of view and mounting height are simulation assumptions.
"""
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from humanoid_sim import model_builder as mb


def assets_directory():
    local = Path(__file__).resolve().parents[1] / 'assets'
    if local.is_dir():
        return local
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory('humanoid_ball_chase')) / 'assets'


def build_scene(spec, options):
    if not options.add_head:
        raise ValueError('Ball-chase scene requires enable_head=true')
    spec.add_material(name='football_pitch', rgba=[0.12,0.38,0.10,1])
    spec.geom('floor').material = 'football_pitch'
    if spec.body(mb.TARGET_BODY) is not None:
        spec.delete(spec.body(mb.TARGET_BODY))
    head = spec.body('head')
    for name in ('head_neck', 'head_shell', 'head_lens'):
        spec.delete(spec.geom(name))
    spec.delete(spec.camera(mb.HEAD_CAMERA))
    fixed = spec.body('torso').add_body(name='d435_mount_base', pos=spec.site('top').pos)
    # Adapter to the robot's pre-existing top attachment site; assumed geometry.
    fixed.add_geom(name='d435_sim_adapter', type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[0,0,-0.035], size=[0.025,0.022,0.035],
                   rgba=[0.15,0.18,0.2,1], mass=0.03, group=2, contype=0, conaffinity=0)
    pitch_angle = math.radians(30.0)
    pitch = head.add_body(name='d435_pitch', pos=[-0.02, 0, 0.088],
                         quat=[math.cos(pitch_angle/2), -math.sin(pitch_angle/2), 0, 0])
    # Neutral mount starts 30 deg downward (0.5236 rad). Range [-60 deg, +45 deg] around neutral
    # gives 30 deg up to 75 deg down total pitch, matching the STS3215 URDF neck_pitch_joint (±75 deg).
    pitch.add_joint(name='head_pitch_joint', type=mujoco.mjtJoint.mjJNT_HINGE,
                    axis=[-1,0,0], range=[-1.0472,0.7854], damping=0.05,
                    frictionloss=0.03, armature=0.001)
    spec.add_actuator(name='head_pitch_servo', target='head_pitch_joint',
                      trntype=mujoco.mjtTrn.mjTRN_JOINT,
                      gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                      biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                      forcelimited=mujoco.mjtLimited.mjLIMITED_TRUE,
                      forcerange=[-2.5,2.5]).gainprm[0] = 1.0
    for part in json.loads((assets_directory() / 'mount.json').read_text()):
        name = part['name']
        mesh_name = 'd435_' + name
        spec.add_mesh(name=mesh_name, file=str(assets_directory() / (name + '.stl')),
                      scale=[0.001]*3)
        group = part['group']
        body = fixed if group == 'fixed' else pitch if group == 'pitch' else head
        # CAD +Y lenses and robot +Y toes point in the same direction.
        pos = [-0.02, 0, 0] if group != 'pitch' else [0, 0, -0.088]
        mass = (0.072 if name == 'REF_D435_envelope' else
                0.060 if name.startswith('REF_DS3225') else
                0.025 if name[:2] in ('01', '02', '03') else 0.0)
        body.add_geom(name=mesh_name, type=mujoco.mjtGeom.mjGEOM_MESH,
                      meshname=mesh_name, pos=pos, quat=[1,0,0,0],
                      rgba=[*part['color'],1], mass=mass, group=2,
                      contype=0, conaffinity=0)
    pitch.add_camera(name=mb.HEAD_CAMERA, pos=[0,0.013,0],
                     quat=mb._quat_from_axes([1,0,0],[0,0,1]),
                     fovy=options.camera_fovy_deg, resolution=list(options.camera_resolution))
    spec.delete(spec.site('head_imu'))
    parameters = json.loads((assets_directory() / 'mount_parameters.json').read_text())
    # CAD board centre is 22.8 mm above the camera/pitch axis. Keep the
    # existing head_imu_link axis convention; the PCB axis marks are references.
    imu_pos = [v * 0.001 for v in parameters['imu_mount']['board_centre_mm']]
    imu_pos[2] -= parameters['pitch_axis_z'] * 0.001
    pitch.add_site(name='head_imu', pos=imu_pos)
    ball = spec.worldbody.add_body(name='chase_ball', pos=[-0.25,1.8,0.11])
    ball.add_freejoint(name='chase_ball_free')
    ball.add_geom(name='chase_ball', type=mujoco.mjtGeom.mjGEOM_SPHERE,
                  size=[0.10,0,0], rgba=[0,0,0,0], mass=0.20,
                  friction=[0.6,0.005,0.001], condim=6, contype=1, conaffinity=1)
    for color in ('white','black'):
        name = 'football_' + color
        spec.add_mesh(name=name, file=str(assets_directory()/(name+'.stl')))
        value = 0.95 if color == 'white' else 0.025
        ball.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                      rgba=[value,value,value,1], mass=0, contype=0, conaffinity=0)


# ---------------------------------------------------------------------------
# Harder perception scene (launch: scene:=hard). Everything added below is
# visual only (contype/conaffinity 0, no mass): physics, contacts and the
# walking task are identical to build_scene. The layout copies what the
# HSLVision images show the detectors miss: a ball in front of a row of robot
# legs, people's legs and white shoes beside it, white lines through it, goal
# posts, advertising boards and hard shadows.

def _visual(parent, name, rgba, **kw):
    return parent.add_geom(name=name, rgba=rgba, contype=0, conaffinity=0, mass=0, group=0, **kw)


def _box(parent, name, pos, half, rgba, yaw=0.0):
    quat = [math.cos(yaw/2), 0, 0, math.sin(yaw/2)]
    return _visual(parent, name, rgba, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=half, quat=quat)


def _capsule(parent, name, a, b, radius, rgba):
    return _visual(parent, name, rgba, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*a, *b], size=[radius, 0, 0])


WHITE_LINE = [0.93, 0.93, 0.9, 1]


def _line(world, name, a, b, width=0.05):
    (x0, y0), (x1, y1) = a, b
    length = math.hypot(x1 - x0, y1 - y0)
    _box(world, name, [(x0+x1)/2, (y0+y1)/2, 0.0012], [length/2, width/2, 0.001], WHITE_LINE,
         yaw=math.atan2(y1 - y0, x1 - x0))


def _field_robot(world, prefix, x, y, jersey):
    """About 0.9 m humanoid facing -Y (toward the chasing robot's camera)."""
    metal, dark = [0.28, 0.28, 0.3, 1], [0.08, 0.08, 0.09, 1]
    for side, dx in (('l', -0.075), ('r', 0.075)):
        _box(world, f'{prefix}_{side}_foot', [x+dx, y-0.02, 0.016], [0.045, 0.075, 0.016], dark)
        _capsule(world, f'{prefix}_{side}_shin', [x+dx, y, 0.05], [x+dx, y, 0.28], 0.032, metal)
        _box(world, f'{prefix}_{side}_shin_plate', [x+dx, y-0.035, 0.17], [0.028, 0.006, 0.07], jersey)
        _capsule(world, f'{prefix}_{side}_thigh', [x+dx, y, 0.30], [x+dx*0.8, y, 0.48], 0.045, jersey)
        _capsule(world, f'{prefix}_{side}_arm', [x+dx*2.1, y, 0.73], [x+dx*2.3, y-0.03, 0.47], 0.03, metal)
    _box(world, f'{prefix}_pelvis', [x, y, 0.51], [0.11, 0.07, 0.05], dark)
    _box(world, f'{prefix}_torso', [x, y, 0.65], [0.13, 0.08, 0.11], jersey)
    _box(world, f'{prefix}_number', [x, y-0.0815, 0.67], [0.05, 0.001, 0.05], [0.95, 0.95, 0.95, 1])
    _box(world, f'{prefix}_head', [x, y, 0.83], [0.065, 0.065, 0.065], metal)
    _box(world, f'{prefix}_visor', [x, y-0.066, 0.84], [0.05, 0.001, 0.025], dark)


def _person(world, prefix, x, y, trousers, shoe=(0.96, 0.96, 0.96, 1)):
    for side, dx in (('l', -0.11), ('r', 0.11)):
        _box(world, f'{prefix}_{side}_shoe', [x+dx, y-0.04, 0.045], [0.05, 0.13, 0.045], list(shoe))
        _capsule(world, f'{prefix}_{side}_leg', [x+dx, y, 0.12], [x+dx*0.8, y, 0.92], 0.065, trousers)
    _box(world, f'{prefix}_torso', [x, y, 1.25], [0.2, 0.12, 0.3], [0.15, 0.3, 0.55, 1])


def build_scene_hard(spec, options):
    build_scene(spec, options)
    world = spec.worldbody
    # Mown turf: two close greens in long stripes plus speckle, instead of one flat colour.
    spec.add_texture(name='turf_hard', type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.12, 0.37, 0.11], rgb2=[0.105, 0.33, 0.095],
                     mark=mujoco.mjtMark.mjMARK_RANDOM, random=0.25,
                     markrgb=[0.08, 0.27, 0.07], width=512, height=512)
    pitch = spec.add_material(name='football_pitch_hard', texrepeat=[2, 16], reflectance=0.0)
    pitch.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'turf_hard'
    spec.geom('floor').material = 'football_pitch_hard'
    # Field lines through and around the ball (ball rests at -0.25, 1.8).
    _line(world, 'line_goal', (-3.0, 2.0), (3.0, 2.0))
    _line(world, 'line_box_l', (-0.6, 2.0), (-0.6, 3.2))
    _line(world, 'line_box_r', (1.4, 2.0), (1.4, 3.2))
    _line(world, 'line_side', (0.9, -0.5), (0.9, 2.0))
    _line(world, 'line_mark_a', (0.25, 2.6), (0.35, 2.6), width=0.04)
    _line(world, 'line_mark_b', (0.3, 2.55), (0.3, 2.65), width=0.04)
    for i in range(10):  # centre-circle arc
        a0, a1 = math.pi * (0.55 + 0.09 * i), math.pi * (0.55 + 0.09 * (i + 1))
        _line(world, f'line_arc_{i}', (-1.6 + 0.75*math.cos(a0), 0.9 + 0.75*math.sin(a0)),
              (-1.6 + 0.75*math.cos(a1), 0.9 + 0.75*math.sin(a1)))
    # A row of robots right behind the ball, as in the ice-ribbon images.
    red, blue = [0.75, 0.08, 0.1, 1], [0.1, 0.2, 0.7, 1]
    for i, (x, y, jersey) in enumerate([(-0.58, 2.18, red), (-0.24, 2.14, red), (0.1, 2.2, red),
                                        (1.2, 3.0, blue), (-1.5, 3.4, blue)]):
        _field_robot(world, f'distractor_robot_{i}', x, y, jersey)
    # People: one standing next to the ball with white shoes, two further away.
    _person(world, 'person_0', 0.32, 1.98, [0.12, 0.15, 0.25, 1])
    _person(world, 'person_1', -1.25, 2.6, [0.05, 0.05, 0.06, 1])
    _person(world, 'person_2', 1.9, 3.6, [0.45, 0.4, 0.33, 1], shoe=(0.1, 0.1, 0.1, 1))
    # Goal and boards behind it.
    for x in (-1.3, 1.3):
        _capsule(world, f'goal_post_{x:+.1f}', [x, 4.2, 0], [x, 4.2, 1.1], 0.05, [0.97, 0.97, 0.97, 1])
    _capsule(world, 'goal_bar', [-1.3, 4.2, 1.1], [1.3, 4.2, 1.1], 0.05, [0.97, 0.97, 0.97, 1])
    colors = [[0.1, 0.2, 0.6, 1], [0.95, 0.95, 0.95, 1], [0.85, 0.15, 0.1, 1], [0.95, 0.8, 0.1, 1]]
    for i in range(12):
        _box(world, f'board_back_{i}', [-3.3 + 0.6*i, 4.9, 0.25], [0.29, 0.02, 0.25], colors[i % 4])
        _box(world, f'board_back_stripe_{i}', [-3.3 + 0.6*i, 4.875, 0.3], [0.2, 0.003, 0.04], colors[(i+1) % 4])
    for i in range(8):
        for x in (-3.0, 3.0):
            _box(world, f'board_side_{x:+.0f}_{i}', [x, -0.5 + 0.7*i, 0.25], [0.02, 0.34, 0.25], colors[(i+2) % 4])
    # Low, hard sunlight: long shadows of legs across the ball and lines.
    world.add_light(name='low_sun', pos=[-2, -1, 3], dir=[0.45, 0.55, -0.7],
                    type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True,
                    diffuse=[0.75, 0.72, 0.65], specular=[0.1, 0.1, 0.1])


def build_scene_shoot(spec, options):
    """Clean, stationary shooting fixture; known goal center is world (0.35, 1.8)."""
    build_scene(spec, options)
    spec.body('chase_ball').pos = [-0.35, 0.95, 0.11]
    center, line, half, height = 0.35, 1.8, 0.65, 0.8
    for index, x in enumerate((center - half, center + half)):
        _capsule(spec.worldbody, f'shot_post_{index}', [x, line, 0],
                 [x, line, height], 0.035, [1, 1, 1, 1])
    _capsule(spec.worldbody, 'shot_crossbar', [center-half, line, height],
             [center+half, line, height], 0.035, [1, 1, 1, 1])
    _line(spec.worldbody, 'shot_goal_line', (center-half, line), (center+half, line))


# ---------------------------------------------------------------------------
# Rules-complete KidSize field (launch: scene:=field), for field localization.
# Same dimensions as humanoid_localization/config/field_kidsize.yaml. The field
# frame is placed so the spawn pose (world origin, toes along world +Y) is at
# field (-2, 0) facing the opponent goal: field x = world y - 2, field y = -world x.
# Visual only, like scene:=hard; physics and the walking task are unchanged.

FIELD_KIDSIZE = dict(length=9.0, width=6.0, goal_width=2.6, goal_post_diameter=0.10,
                     goal_area_length=1.0, goal_area_width=3.0, penalty_area_length=2.0,
                     penalty_area_width=5.0, penalty_mark_distance=1.5, centre_circle_radius=0.75,
                     line_width=0.05, border_strip_width=1.0, goal_height=1.2)
FIELD_ORIGIN_WORLD = (0.0, 2.0)   # world position of the centre mark
FIELD_X_AXIS_WORLD = math.pi / 2  # world heading of the field +x axis


def field_to_world(x, y):
    c, s = math.cos(FIELD_X_AXIS_WORLD), math.sin(FIELD_X_AXIS_WORLD)
    return FIELD_ORIGIN_WORLD[0] + c * x - s * y, FIELD_ORIGIN_WORLD[1] + s * x + c * y


def build_scene_field(spec, options):
    build_scene(spec, options)
    world = spec.worldbody
    spec.add_texture(name='turf_field', type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.12, 0.37, 0.11], rgb2=[0.105, 0.33, 0.095],
                     mark=mujoco.mjtMark.mjMARK_RANDOM, random=0.25,
                     markrgb=[0.08, 0.27, 0.07], width=512, height=512)
    pitch = spec.add_material(name='football_pitch_field', texrepeat=[2, 16], reflectance=0.0)
    pitch.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'turf_field'
    spec.geom('floor').material = 'football_pitch_field'
    d = FIELD_KIDSIZE
    hl, hw, lw = d['length'] / 2, d['width'] / 2, d['line_width']

    def line(name, a, b, width=lw):
        _line(world, 'field_' + name, field_to_world(*a), field_to_world(*b), width)

    # Lines are drawn with their centre on the nominal coordinate (the localization model's convention).
    line('touch_r', (-hl - lw / 2, -hw), (hl + lw / 2, -hw))
    line('touch_l', (-hl - lw / 2, hw), (hl + lw / 2, hw))
    line('halfway', (0.0, -hw), (0.0, hw))
    for side, sx in (('own', -1.0), ('opp', 1.0)):
        gx = sx * hl
        line(f'goal_{side}', (gx, -hw), (gx, hw))
        for area, depth, width in (('ga', d['goal_area_length'], d['goal_area_width']),
                                   ('pa', d['penalty_area_length'], d['penalty_area_width'])):
            ix, w2 = gx - sx * depth, width / 2
            line(f'{area}_{side}_r', (gx, -w2), (ix - sx * lw / 2, -w2))
            line(f'{area}_{side}_l', (gx, w2), (ix - sx * lw / 2, w2))
            line(f'{area}_{side}_front', (ix, -w2 - lw / 2), (ix, w2 + lw / 2))
        px = gx - sx * d['penalty_mark_distance']
        line(f'pm_{side}_a', (px - 0.05, 0.0), (px + 0.05, 0.0))
        line(f'pm_{side}_b', (px, -0.05), (px, 0.05))
        post_y = d['goal_width'] / 2 + d['goal_post_diameter'] / 2
        r = d['goal_post_diameter'] / 2
        top = d['goal_height']
        for sy in (-1.0, 1.0):
            wx, wy = field_to_world(gx, sy * post_y)
            _capsule(world, f'field_post_{side}_{sy:+.0f}', [wx, wy, 0], [wx, wy, top], r, [0.97, 0.97, 0.97, 1])
        (ax, ay), (bx, by) = field_to_world(gx, -post_y), field_to_world(gx, post_y)
        _capsule(world, f'field_bar_{side}', [ax, ay, top], [bx, by, top], r, [0.97, 0.97, 0.97, 1])
        # Net frame behind the goal line (dark, thin) so the goal reads as a goal.
        for sy in (-1.0, 1.0):
            (ax, ay), (bx, by) = field_to_world(gx, sy * post_y), field_to_world(gx + sx * 0.6, sy * post_y)
            _capsule(world, f'field_net_{side}_{sy:+.0f}', [ax, ay, top], [bx, by, top], 0.015, [0.3, 0.3, 0.3, 1])
    n = 48
    rad = d['centre_circle_radius']
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        line(f'circle_{i}', (rad * math.cos(a0), rad * math.sin(a0)), (rad * math.cos(a1), rad * math.sin(a1)))
    line('centre_mark', (-0.05, 0.0), (0.05, 0.0))
    # Advertising boards just outside the border strip (texture for VO, not a landmark).
    colors = [[0.1, 0.2, 0.6, 1], [0.95, 0.95, 0.95, 1], [0.85, 0.15, 0.1, 1], [0.95, 0.8, 0.1, 1]]
    bx_, by_ = hl + d['border_strip_width'] + 0.1, hw + d['border_strip_width'] + 0.1
    k = 0
    for i, x in enumerate(np.arange(-bx_ + 0.3, bx_, 0.6)):
        for sy in (-1.0, 1.0):
            wx, wy = field_to_world(x, sy * by_)
            _box(world, f'field_board_t{i}_{sy:+.0f}', [wx, wy, 0.25], [0.29, 0.02, 0.25], colors[k % 4],
                 yaw=FIELD_X_AXIS_WORLD)
            k += 1
    for i, y in enumerate(np.arange(-by_ + 0.3, by_, 0.6)):
        for sx in (-1.0, 1.0):
            wx, wy = field_to_world(sx * bx_, y)
            _box(world, f'field_board_g{i}_{sx:+.0f}', [wx, wy, 0.25], [0.29, 0.02, 0.25], colors[k % 4],
                 yaw=FIELD_X_AXIS_WORLD + math.pi / 2)
            k += 1


class _TranslatedGeomParent:
    """Place local robot geometry directly in a parent without adding a body."""

    def __init__(self, parent, x, y):
        self.parent, self.x, self.y = parent, x, y

    def add_geom(self, **kwargs):
        kwargs = dict(kwargs)
        if 'pos' in kwargs:
            pos = list(kwargs['pos'])
            pos[0] += self.x
            pos[1] += self.y
            kwargs['pos'] = pos
        if 'fromto' in kwargs:
            points = list(kwargs['fromto'])
            points[0] += self.x
            points[1] += self.y
            points[3] += self.x
            points[4] += self.y
            kwargs['fromto'] = points
        return self.parent.add_geom(**kwargs)


def _add_robot_geoms(parent, prefix, jersey, fallen=False):
    """Add the shared visual-only 0.9 m humanoid geometry in parent coordinates."""
    metal, dark = [0.28, 0.28, 0.3, 1], [0.08, 0.08, 0.09, 1]
    for side, dx in (('l', -0.075), ('r', 0.075)):
        arm_y = 0.02 if fallen else -0.03
        _box(parent, f'{prefix}_{side}_foot', [dx, -0.02, 0.016], [0.045, 0.075, 0.016], dark)
        _capsule(parent, f'{prefix}_{side}_shin', [dx, 0, 0.05], [dx, 0, 0.28], 0.032, metal)
        _box(parent, f'{prefix}_{side}_shin_plate', [dx, -0.035, 0.17], [0.028, 0.006, 0.07], jersey)
        _capsule(parent, f'{prefix}_{side}_thigh', [dx, 0, 0.30], [dx*0.8, 0, 0.48], 0.045, jersey)
        _capsule(parent, f'{prefix}_{side}_arm',
                 [dx*2.1, 0, 0.73], [dx*2.3, arm_y, 0.47], 0.03, metal)
    _box(parent, f'{prefix}_pelvis', [0, 0, 0.51], [0.11, 0.07, 0.05], dark)
    _box(parent, f'{prefix}_torso', [0, 0, 0.65], [0.13, 0.08, 0.11], jersey)
    _box(parent, f'{prefix}_number', [0, -0.0815, 0.67], [0.05, 0.001, 0.05],
         [0.95, 0.95, 0.95, 1])
    _box(parent, f'{prefix}_head', [0, 0, 0.83], [0.065, 0.065, 0.065], metal)
    _box(parent, f'{prefix}_visor', [0, -0.066, 0.84], [0.05, 0.001, 0.025], dark)


BENCH_ROBOTS = ('opp_moving_0', 'opp_static_0', 'opp_fallen_0')


def bench_robot_footprints():
    """Local oriented bounding-box dimensions [length, width, height] in metres."""
    return {
        'opp_moving_0': [0.36, 0.24, 0.90],
        'opp_static_0': [0.36, 0.24, 0.90],
        'opp_fallen_0': [0.90, 0.36, 0.22],
    }


def build_scene_bench(spec, options):
    """KidSize field plus three visual-only mocap opponents for obstacle scoring."""
    build_scene_field(spec, options)
    red, blue = [0.75, 0.08, 0.1, 1], [0.1, 0.2, 0.7, 1]
    moving = spec.worldbody.add_body(name='opp_moving_0', pos=[0.0, -20.0, 0.0], mocap=True)
    static = spec.worldbody.add_body(name='opp_static_0', pos=[-0.9, 2.7, 0.0], mocap=True)
    half_sqrt = math.sqrt(0.5)
    fallen = spec.worldbody.add_body(
        name='opp_fallen_0', pos=[0.0, -20.0, 0.10],
        quat=[half_sqrt, half_sqrt, 0.0, 0.0], mocap=True)
    _add_robot_geoms(moving, 'opp_moving_0', red)
    _add_robot_geoms(static, 'opp_static_0', blue)
    _add_robot_geoms(fallen, 'opp_fallen_0', blue, fallen=True)
