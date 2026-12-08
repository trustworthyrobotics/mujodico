from pathlib import Path
import tempfile
import mujoco
from mujodico.examples.trajopt.tasks.task import Task, quat_error
from mujodico.examples.trajopt.tasks.task_playback import TaskPlayback
from mujodico.examples.trajopt.tasks import util_uplot
import numpy as np
import viser


_XML = """
<mujoco model="right_allegro_hand scene">
  <custom>
    <text name="contact_approx" data="hunt-crossley"/>
    <numeric name="contact_smoothing" data="0.002"/>
  </custom>

  <option timestep="0.02"  />
  <option integrator="implicitfast" />
  <option iterations="40" tolerance="1e-6" />

  <include file="right_hand2.xml"/>

  <worldbody>
    <geom name="grid" type="plane" size="0 0 1"
          contype="0" conaffinity="0" rgba="0.8 0.8 0.8 1" />
    <body name="object" pos="-0.025 0 0.026">
      <joint name="object_joint" type="free" damping="0.05" armature="0.002"/>
      <geom type="capsule" size="0.015" fromto="0 -0.08 0 0 0.08 0" rgba="0.5 0.7 0.5 1"
            friction="0.7" density="600" solref="0.02 1" solimp="0.9 0.95 0.001"/>
      <geom name="angle_indicator" type="sphere" size="0.005" pos="0 0 0.011" rgba="0 0 0 1"
            contype="0" conaffinity="0" />
    </body>
  </worldbody>

</mujoco>
"""


class AllegroPen(Task):

  def __init__(self, seed=0):
    dir = Path(__file__).resolve().parent
    allegro_xml_path = dir / 'models' / 'wonik_allegro' / 'right_hand2.xml'

    with tempfile.NamedTemporaryFile(
        mode='w',
        suffix='.xml',
        dir=allegro_xml_path.parent,
        delete=False,
    ) as f:
      f.write(_XML)

    scene_path = f.name
    model = mujoco.MjModel.from_xml_path(scene_path)
    Path(scene_path).unlink()
    data = mujoco.MjData(model)

    horizon = 200

    x_0 = np.concatenate((data.qpos, data.qvel))
    x_0[0:4] = np.deg2rad([0, 70, 80, 60])
    x_0[4:8] = np.deg2rad([0, 40, 60, 30])
    x_0[8:12] = np.deg2rad([0, 70, 80, 60])
    x_0[12:16] = np.deg2rad([50, 110, 80, 60])

    x_goal = x_0.copy()
    x_goal[16:19] += np.array([0.051, -0.022, 0.074])
    x_goal[19:23] = np.array([np.cos(np.pi/4), np.sin(np.pi/4), 0.0, 0.0])

    Q = np.diag([0.0] * 16 + [100] * 3 + [0.01] * 3 + [0.0] * 22)
    Qf = Q * 40.0

    u_ref = x_0[:16]
    R = np.eye(16) * 0.01


    super().__init__(
        model=model,
        horizon=horizon,
        x_0=x_0,
        x_goal=x_goal,
        Q=Q,
        Qf=Qf,
        u_ref=u_ref,
        R=R,
    )

  def update_visualization(self, visualizer: TaskPlayback, traj: dict, k: int):
    super().update_visualization(visualizer, traj, k)
    xs = np.asarray(traj['xs'])
    ts = np.arange(len(xs)) * self.model.opt.timestep

    attitude_error = np.rad2deg(
        np.linalg.norm(quat_error(self.x_goal[19:23], xs[:, 19:23]), axis=1)
    )

    values = np.column_stack([xs[:, 16:19], attitude_error])
    goals = np.r_[self.x_goal[16:19], 0.0]

    labels = [
        'X Position (m)',
        'Y Position (m)',
        'Z Position (m)',
        'Attitude error (deg)',
    ]
    visualizer.set_plot(
        'trajectory',
        util_uplot.UplotFigure(
            tuple(
                util_uplot.time_series_panel(
                    ts,
                    values[:, i],
                    k + 1,
                    ylabel=label,
                    references=(util_uplot.ReferenceLine(goals[i]),),
                    xlabel='Time (sec)' if i == len(labels) - 1 else '',
                )
                for i, label in enumerate(labels)
            )
        ),
    )


if __name__ == '__main__':
  task = AllegroPen()
  task.print_summary()

  import mjviser
  model = task.model
  server = viser.ViserServer()
  scene = mjviser.ViserMujocoScene(server, model, num_envs=1)
  scene.camera_tracking_enabled = False

  data = mujoco.MjData(model)
  data.qpos = task.x_0[:model.nq]
  mujoco.mj_kinematics(model, data)
  scene.update_from_mjdata(data)
  server.sleep_forever()
