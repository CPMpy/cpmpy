from setuptools import find_packages, setup
from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
from setuptools.command.build_py import build_py as _build_py
import codecs
import importlib.util
import os.path
import shutil

def _load_sync_skills():
    """
    Load skills/sync_into_package.py without importing the cpmpy package.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skills", "sync_into_package.py")
    spec = importlib.util.spec_from_file_location("cpmpy_sync_skills", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.sync_skills


def _remove_staged_skills(cmd):
    """
    Drop the skill copy that setuptools stages under build/lib.

    library-skills scans the whole checkout for ``.agents/skills`` and skips a
    skill name when it finds more than one directory. The source copy in
    ``cpmpy/.agents/skills`` is the one editable installs should discover; the
    staged copy is only needed while the wheel is being packed.
    """
    build = cmd.get_finalized_command("build")
    staged = os.path.join(build.build_lib, "cpmpy", ".agents")
    if os.path.isdir(staged):
        shutil.rmtree(staged)


class build_py(_build_py):
    """
    Copy authored skills/ into cpmpy/.agents/skills/ before packaging.
    """

    def run(self):
        _load_sync_skills()()
        super().run()


class bdist_wheel(_bdist_wheel):
    def run(self):
        super().run()
        _remove_staged_skills(self)

def read(rel_path):
    here = os.path.abspath(os.path.dirname(__file__))
    with codecs.open(os.path.join(here, rel_path), 'r') as fp:
        return fp.read()

def get_version(rel_path):
    for line in read(rel_path).splitlines():
        if line.startswith('__version__'):
            delim = '"' if '"' in line else "'"
            return line.split(delim)[1]
    else:
        raise RuntimeError("Unable to find version string.")

with open("README.md", "r", encoding="utf8") as readme_file:
    long_description = readme_file.read()


solver_dependencies = {
    "ortools": ["ortools>=9.15"],
    "z3": ["z3-solver>=5.0.0"],
    "choco": ["pychoco>=0.3.0"],  # table short-table API uses uvalue (renamed in 0.3.0)
    "exact": ["exact>=2.1.0,!=2.1.1,!=2.1.2"], # 2.1.1 and 2.1.2 (py3.13-only wheels) are broken, use >=2.2.1 on py3.13
    "minizinc": ["minizinc>=0.7.0"],
    "pysat": ["python-sat>=1.8.dev4,<1.9dev17"],
    "gurobi": ["gurobipy>=11.0.0"],
    "highs": ["highspy <=1.14.0"],
    "pysdd": ["pysdd>=0.2.11"],
    "gcs": ["gcspy>=0.1.9"], # first version to pass all tests
    "cpo": ["docplex>=2.28.240"],
    "pumpkin": ["pumpkin-solver>=0.3.0"], # CPMpy requires features only available from Pumpkin version >=0.3.0
    "pindakaas": ["pindakaas>=0.5.0,<0.6.0"],
    "cplex": ["docplex>=2.28.240", "cplex>=20.1.0.4"],
    "scip": ["pyscipopt>=6.1"],
    "rc2": ["python-sat>=1.9.dev5,<1.9dev17", "pypblib"],
    "hermax": ["hermax>=1.3.4"],
}
solver_dependencies["all"] = list({pkg for group in solver_dependencies.values() for pkg in group}) 

format_dependencies = {
    "io.mps": ["pyscipopt"],
    "io.lp": ["pyscipopt"],
    "io.cip": ["pyscipopt"],
    "io.fzn": ["pyscipopt"],
    "io.gms": ["pyscipopt"],
    "io.pip": ["pyscipopt"],
    "io.scip": ["pyscipopt"],
    "io.dimacs": solver_dependencies["pindakaas"],  # Required for write_dimacs (uses to_cnf transformation)
    "io.cnf": solver_dependencies["pindakaas"],  # Required for write_dimacs (uses to_cnf transformation)
    "io.wcnf": solver_dependencies["pindakaas"],  # Required for write(..., format="wcnf") via DIMACS writer path
    "io.opb": [],  # No external dependencies
    "io.xcsp3": ["pycsp3"],
}
format_dependencies["io.all"] = list({pkg for group in format_dependencies.values() for pkg in group})

docs_require = [
    "sphinx>=5.3.0",
    "sphinx_rtd_theme>=2.0.0",
    "myst_parser",
    "sphinx-automodapi",
    "readthedocs-sphinx-search>=0.3.2",
    "sphinx_llm",
]

setup(
    name='cpmpy',
    version=get_version("cpmpy/__init__.py"),
    author='Tias Guns',
    author_email="tias.guns@kuleuven.be",
    license_expression='Apache-2.0',
    description='A numpy-based library for modeling constraint programming problems',
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/CPMpy/cpmpy",
    packages=find_packages(),
    include_package_data=True,
    zip_safe=False,
    install_requires=[
        'ortools>=9.15',
        'numpy>=1.5',
        'setuptools',
        'packaging', # to check solver versions
    ],
    extras_require={
        # Solvers
        **solver_dependencies,
        **format_dependencies,
        # Tools
        "xcsp3": ["pycsp3", "requests", "tqdm", "matplotlib", "psutil", "filelock", "gnureadline; platform_system != 'Windows'", "pyreadline3; platform_system == 'Windows'"], # didn't add CLI-specific req since some are not cross-platform
        # Other
        "test": ["pytest", "pytest-timeout"],
        "type": ["mypy", "types-tqdm"],
        "docs": docs_require,
        "skills": ["library-skills"],
    },
    cmdclass={
        "build_py": build_py,
        "bdist_wheel": bdist_wheel,
    },
    entry_points={
        'console_scripts': [
            'cpmpy = cpmpy.cli:main',
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3 :: Only",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.10'
)
