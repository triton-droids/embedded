from glob import glob

from setuptools import find_packages, setup

name = 'humanoid_localization'
setup(
    name=name, version='0.1.0', packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + name]),
        ('share/' + name, ['package.xml', 'README.md']),
        ('share/' + name + '/config', glob('config/*')),
        ('share/' + name + '/launch', glob('launch/*.py')),
        ('share/' + name + '/static', glob('static/*')),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='Triton Droids', maintainer_email='rul039@ucsd.edu', license='MIT',
    description='Body IMU, visual and leg-kinematic localization',
    entry_points={'console_scripts': [
        'vio_localizer = humanoid_localization.node:main',
        'field_localizer = humanoid_localization.field_node:main',
        'leg_odometry = humanoid_localization.leg_odometry_node:main',
        'pico_head_bridge = humanoid_localization.head_bridge:main',
        'vio_stream = humanoid_localization.vio_stream:main',
    ]},
)
