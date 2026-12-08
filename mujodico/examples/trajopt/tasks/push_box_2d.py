import mujoco
from mujodico.examples.trajopt.tasks.task import Task
from mujodico.examples.trajopt.tasks.task_playback import TaskPlayback
from mujodico.examples.trajopt.tasks import util_plotly
import numpy as np


_XML = """
<mujoco model="push_box_2d">
  <custom>
    <text name="contact_approx" data="hunt-crossley"/>
    <numeric name="contact_smoothing" data="0.02"/>
  </custom>

  <option timestep="0.05"  />
  <option integrator="implicitfast" />
  <option iterations="20" tolerance="1e-5" />

  <default>
    <geom condim="1" />
  </default>

  <worldbody>
    <geom name="grid" type="plane" size="0 0 1"
          contype="0" conaffinity="0" rgba="0.8 0.8 0.8 1" />

    <body name="pusher" pos="0 0 0">
      <joint name="pusher_slide_x" type="slide" axis="1 0 0" range="-1 1" />
      <joint name="pusher_slide_y" type="slide" axis="0 1 0" range="-1 1" />

      <geom name="pusher_geom"
            type="sphere"
            size="0.03"
            rgba="1 0 0 1" />
    </body>

    <body name="object" pos="0 0 0">
      <joint name="object_slide_x" type="slide" axis="1 0 0" range="-1 1" damping="20" />
      <joint name="object_slide_y" type="slide" axis="0 1 0" range="-1 1" damping="20" />
      <joint name="object_rotate" type="hinge" damping="0.4" />

      <geom name="object_geom"
            type="box"
            size="0.15 0.08 0.05"
            rgba="0 0 1 1" />
    </body>

  </worldbody>

  <actuator>
    <velocity name="pusher_vel_x" joint="pusher_slide_x" kv="10" ctrlrange="-0.5 0.5" />
    <velocity name="pusher_vel_y" joint="pusher_slide_y" kv="10" ctrlrange="-0.5 0.5" />
  </actuator>

</mujoco>
"""


class PushBox2d(Task):

  def __init__(self, seed=0):
    model = mujoco.MjModel.from_xml_string(_XML)
    horizon = 80

    rng = np.random.default_rng(seed)

    x_0 = np.concatenate((
        [-0.1, -0.15],
        rng.uniform([0.1, 0.05, -1.0], [0.3, 0.25, 1.0]),
        [0.0] * 5,
    ))
    x_goal = np.array([0.0, 0.0, 0.0, 0.0, 0.0] + [0.0] * 5)
    Q = np.diag([0.0, 0.0, 5.0, 5.0, 0.1, 0.0, 0.0, 0.01, 0.01, 0.001])
    Qf = Q * 80

    u_ref = np.array([0.0, 0.0])
    R = np.eye(2) * 0.01


    super().__init__(
        model=model,
        horizon=horizon,
        x_0=x_0,
        x_goal=x_goal,
        Q=Q,
        Qf=Qf,
        u_ref=u_ref,
        R=R,
        planar_normal=(0.0, 0.0, 1.0),
    )

  def update_visualization(self, visualizer: TaskPlayback, traj: dict, k: int):
    super().update_visualization(visualizer, traj, k)

    xs = traj['xs']

    fig = util_plotly.new_fig()
    util_plotly.add_line(
        fig=fig,
        x=xs[:k+1, 0],
        y=xs[:k+1, 1],
        name='Pusher',
        color='red',
    )
    util_plotly.add_circle(
        fig=fig,
        x=xs[k, 0],
        y=xs[k, 1],
        r=0.03,
        color='red',
    )
    util_plotly.add_line(
        fig=fig,
        x=xs[:k+1, 2],
        y=xs[:k+1, 3],
        name='Object',
        color='blue',
    )
    util_plotly.add_rectangle(
        fig=fig,
        x=xs[k, 2],
        y=xs[k, 3],
        theta=xs[k, 4],
        w=0.3, h=0.16,
        color='blue',
    )
    util_plotly.add_rectangle(
        fig=fig,
        x=self.x_goal[2],
        y=self.x_goal[3],
        theta=self.x_goal[4],
        w=0.3, h=0.16,
        name='Object goal',
        color='blue',
        opacity=0.2,
    )
    fig.update_layout(
        xaxis_title='x',
        yaxis_title='y',
        xaxis={'range': [-1, 1]},
        yaxis={'range': [-1, 1], 'scaleanchor': 'x', 'scaleratio': 1},
    )
    visualizer.set_plot('visualization', fig)


if __name__ == '__main__':
  PushBox2d().print_summary()
