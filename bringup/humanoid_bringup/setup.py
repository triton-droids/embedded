from glob import glob

from setuptools import find_packages, setup

package_name = 'humanoid_bringup'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Triton Droids',
    maintainer_email='rul039@ucsd.edu',
    description='Real-robot control, safety and head-perception bringup',
    license='MIT',
    entry_points={
        'console_scripts': [
            'action_mux_node = humanoid_bringup.action_mux_node:main',
            'pico_head_bridge = humanoid_bringup.pico_head_bridge:main',
            'triton_head_adapter = humanoid_bringup.triton_head_adapter:main',
        ],
    },
)
