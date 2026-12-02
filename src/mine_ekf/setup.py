from glob import glob
import os
from setuptools import find_packages, setup

package_name = "mine_ekf"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*")),
        (os.path.join("share", package_name, "launch"), glob("launch/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Team",
    maintainer_email="team@example.com",
    description="Custom EKF with online calibration and learned LiDAR degeneracy weighting.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "ekf_node = mine_ekf.ekf_node:main",
        ],
    },
)
