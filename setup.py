import os

from setuptools import Command, find_packages, setup

_HERE = os.path.dirname(os.path.abspath(__file__))

__lib_name__ = "DuoAlign"
__lib_version__ = "0.1.0"
__description__ = "DuoAlign: Multi-View Hierarchical Alignment Learning x SpatialGlue for spatial multi-omics"
__url__ = ""
__author__ = "SpatioDAG-Glue team"
__author_email__ = ""
__license__ = "MIT"
__keywords__ = ["Spatial multi-omics", "Cross-omics integration", "Deep learning", "Graph neural networks",
                "Prototype contrastive learning", "Optimal transport"]

# Runtime dependencies. Exact versions are pinned in requirements.txt (pip) and
# environment.yml (conda), which are the supported installation paths.
__requires__ = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "numba",
    "h5py",
    "anndata",
    "scanpy",
    "scikit-misc",
    "umap-learn",
    "matplotlib",
    "seaborn",
    "torch",
]

with open(os.path.join(_HERE, "README.md"), "r", encoding="utf-8") as f:
    __long_description__ = f.read()

setup(
    name = __lib_name__,
    version = __lib_version__,
    description = __description__,
    url = __url__,
    author = __author__,
    author_email = __author_email__,
    license = __license__,
    packages = ["DuoAlign"],
    install_requires = __requires__,
    python_requires = ">=3.8",
    zip_safe = False,
    include_package_data = True,
    long_description = __long_description__,
    long_description_content_type="text/markdown"
)
