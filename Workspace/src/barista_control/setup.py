from setuptools import find_packages, setup

package_name = 'barista_control'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='RBE501 Barista Team',
    maintainer_email='selmansouri@wpi.com',
    description='Barista robot pouring planning and control.',
    license='TODO',
    entry_points={
        'console_scripts': [
            'ur5_kinematics_node = barista_control.nodes.ur5_kinematics_node:main',
            'cartesian_controller = barista_control.nodes.cartesian_controller:main',
            'dynamic_controller = barista_control.nodes.dynamic_controller:main',

            'liquid_sim = barista_control.nodes.liquid_sim:main',
            'liquid_estimator = barista_control.nodes.liquid_estimator:main',
            'vision_node = barista_control.nodes.vision_node:main',
            'liquid_plot = barista_control.nodes.liquid_plot:main',

            'barista_task = barista_control.nodes.barista_task:main',

        ],
    },
)
