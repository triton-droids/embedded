from glob import glob
from setuptools import find_packages, setup

name = 'humanoid_ball_chase'
setup(name=name, version='0.1.0', packages=find_packages(),
      data_files=[('share/ament_index/resource_index/packages', ['resource/'+name]),
                  ('share/'+name, ['package.xml', 'README.md', 'requirements.txt']),
                  ('share/'+name+'/assets', glob('assets/*.onnx') + glob('assets/*.json')),
                  ('share/'+name+'/config', glob('config/*.yaml')),
                  ('share/'+name+'/launch', glob('launch/*.launch.py'))],
      install_requires=['setuptools'], zip_safe=True, license='MIT',
      maintainer='Triton Droids', maintainer_email='maxf6.283@gmail.com',
      description='D435 ball perception, world model and pursuit planning',
      entry_points={'console_scripts':[
          'ball_chase_vision = humanoid_ball_chase.vision_node:main',
          'ball_chase_astar = humanoid_ball_chase.planner_node:main',
          'ball_chase_avoidance = humanoid_ball_chase.avoidance_node:main',
          'ball_chase_depth_obstacles = humanoid_ball_chase.depth_obstacle_node:main',
          'isaac_roi_merger = humanoid_ball_chase.isaac_roi_node:main_merger',
          'isaac_roi_crop = humanoid_ball_chase.isaac_roi_node:main_crop']})
