"""Build the C++ solver and the official BELLHOP from source copies into isolated build workspaces.

Neither source tree is modified: sources are copied into a build workspace that is disjoint from
both trees. The solver copy keeps ``tests/`` so that the parity readers (``bellhop_parity.py``
and ``batch_parity.py``) can be imported from the snapshot.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path


def _git_commit(path: Path) -> str:
    """Commit of a source tree: from an explicit ``.source-commit`` marker, else its enclosing git
    repository, else 'unavailable'."""
    marker = path / '.source-commit'
    if marker.is_file():
        return marker.read_text().strip()
    try:
        root = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=path, text=True,
                                       stderr=subprocess.DEVNULL).strip()
        resolved_root, resolved_path = Path(root).resolve(), path.resolve()
        if resolved_path != resolved_root and resolved_root not in resolved_path.parents:
            return 'unavailable'
        dirty = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=path,
                                        text=True, stderr=subprocess.DEVNULL).strip()
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=path, text=True,
                                         stderr=subprocess.DEVNULL).strip()
        return commit + ('+dirty' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unavailable'


def build_swift(settings: dict, *, rebuild: bool) -> dict:
    """Return {'grid','batch','snapshot','commit'}; builds when ``rebuild`` or a product is missing."""
    run = settings['run']
    source, work = run['upstream'], run['build_workspace']
    for name in ('Makefile', 'src/trajectory/trajectory_pipeline.cpp', 'tests/grid/tools/bellhop_parity.py'):
        if not (source / name).is_file():
            raise ValueError(f'run.upstream is not a valid solver directory: missing {name}')
    if 'runBatches' not in (source / 'src/trajectory/trajectory_pipeline.cpp').read_text():
        raise ValueError('run.upstream does not support --target-batch-size (missing runBatches)')
    bin_dir = work / 'bin'
    grid, batch = bin_dir / 'swift_ray_grid', bin_dir / 'swift_ray_batch'
    snapshot = work / 'source-snapshot'
    commit = _git_commit(source)
    stamp = work / 'build-metadata.json'
    compiler_version = subprocess.check_output([run['cxx'], '--version'], text=True).splitlines()[0]
    metadata = {'commit': commit, 'cxx': run['cxx'], 'compiler_version': compiler_version}
    if rebuild or not (stamp.is_file() and grid.is_file() and batch.is_file()) or json.loads(stamp.read_text()) != metadata:
        work.mkdir(parents=True, exist_ok=True)
        for name in ('bin', 'lib', 'obj', 'source-snapshot'):
            if (work / name).exists():
                shutil.rmtree(work / name)
        (work / '.build-config').unlink(missing_ok=True)
        snapshot.mkdir()
        shutil.copy2(source / 'Makefile', snapshot / 'Makefile')
        for name in ('app', 'include', 'src', 'tests'):
            shutil.copytree(source / name, snapshot / name, ignore=shutil.ignore_patterns('__pycache__'))
        argv = ['make', f'-j{run["jobs"]}', 'CXX=' + run['cxx'], 'BUILD_DIR=' + str(work),
                'BIN_DIR=' + str(bin_dir), 'SWIFT_BUILD_COMMIT=' + commit, 'dirs', str(grid), str(batch)]
        with (work / 'build.log').open('w') as log:
            subprocess.run(argv, cwd=snapshot, stdout=log, stderr=subprocess.STDOUT, check=True)
        stamp.write_text(json.dumps(metadata, indent=2) + '\n')
    for product in (grid, batch):
        if not product.is_file():
            raise FileNotFoundError(f'missing {product}; use --rebuild')
    return {'grid': grid, 'batch': batch, 'snapshot': snapshot, 'commit': commit}


def bellhop_stale(raw: dict, binary: Path, meta_path: Path) -> bool:
    """Check the binary, toolbox location, compiler identity/version and build flags."""
    if not binary.is_file() or not meta_path.is_file():
        return True
    try:
        meta = json.loads(meta_path.read_text())
    except ValueError:
        return True
    return any(meta.get(key) != value for key, value in
               (('upstream', str(raw['upstream'])), ('compiler', raw['fc']), ('flags', raw['fflags']),
                ('compiler_version', subprocess.check_output([raw['fc'], '--version'], text=True).splitlines()[0])))


def build_bellhop(settings: dict, *, rebuild: bool) -> Path:
    """Official BELLHOP, one single-threaded executable, built with the declared Fortran flags."""
    raw = settings['bellhop']
    source, work = raw['upstream'], raw['build_workspace']
    flags = raw['fflags']
    if any(t in f.lower() for f in flags for t in ('openmp', 'parallel')):
        raise ValueError('bellhop.fflags must not enable solver threading')
    for name in ('Makefile', 'misc/Makefile', 'Bellhop/Makefile', 'Bellhop/bellhop.f90'):
        if not (source / name).is_file():
            raise ValueError(f'bellhop.upstream lacks {name}')
    binary = work / 'bin/bellhop.exe'
    meta_path = work / 'build-metadata.json'
    if rebuild or raw.get('rebuild') or bellhop_stale(raw, binary, meta_path):
        snapshot = work / 'source-snapshot'
        work.mkdir(parents=True, exist_ok=True)
        if snapshot.exists():
            shutil.rmtree(snapshot)
        for name in ('misc', 'Bellhop'):
            shutil.copytree(source / name, snapshot / name,
                            ignore=shutil.ignore_patterns('*.o', '*.mod', '*.exe', '*.a', '*_genmod.f90'))
        shutil.copy2(source / 'Makefile', snapshot / 'Makefile')
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.unlink(missing_ok=True)
        with (work / 'build.log').open('w') as log:
            for folder, target in (('misc', 'libmisc.a'), ('Bellhop', 'bellhop.exe')):
                subprocess.run(['make', '-j1', 'FC=' + raw['fc'], 'FFLAGS=' + ' '.join([*flags, '-I../misc']),
                                target], cwd=snapshot / folder, stdout=log, stderr=subprocess.STDOUT, check=True)
        shutil.copy2(snapshot / 'Bellhop/bellhop.exe', binary)
        meta_path.write_text(json.dumps({
            'upstream': str(source), 'compiler': raw['fc'], 'flags': flags,
            'compiler_version': subprocess.check_output([raw['fc'], '--version'], text=True).splitlines()[0]},
            indent=2) + '\n')
    if not os.access(binary, os.X_OK):
        raise FileNotFoundError(f'{binary} is not executable')
    return binary


def upstream_tool_paths(snapshot: Path) -> list[str]:
    """sys.path entries that expose the upstream parity readers from the source snapshot."""
    return [str(snapshot / 'tests/grid/tools'), str(snapshot / 'tests/batch/tools')]
