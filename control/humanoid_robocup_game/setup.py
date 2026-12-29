from setuptools import setup

name = 'humanoid_robocup_game'
setup(
    name=name, version='0.1.0', packages=[name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + name]),
        ('share/' + name, ['package.xml', 'README.md']),
        ('share/' + name + '/launch', ['launch/robocup_game.launch.py']),
    ],
    install_requires=['setuptools'],
    entry_points={'console_scripts': [
        'robocup_game_node = humanoid_robocup_game.robocup_game_node:main',
    ]},
)
