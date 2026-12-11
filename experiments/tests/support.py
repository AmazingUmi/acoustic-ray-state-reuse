"""Shared test helpers: import path, configuration, and a small official-style environment."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'src'))
CONFIG = HERE.parent / 'config.example.toml'

# Optional Acoustics Toolbox tests directory (set ACOUSTICS_TOOLBOX_TESTS_DIR to enable AT scene tests).
_AT_ENV = os.environ.get('ACOUSTICS_TOOLBOX_TESTS_DIR', '').strip()
OFFICIAL_TESTS = Path(_AT_ENV) if _AT_ENV else Path('/nonexistent/acoustics-toolbox/tests')
SWIFT_RAY = REPO_ROOT / 'solver'

SAMPLE_ENV = """'Sample scene'          ! TITLE
 230.0                  ! FREQ (Hz)
 1                      ! NMedia
'CVW'                   ! SSPOPT
 0  0.0  100.0          ! N sigma depth
 0.0 1500.0 /
 100.0 1480.0 /
'A' 0.0
 100.0 1600.0 0.0 1.8 0.8 0.0 /
 2                      ! NSD
 30.0 70.0 /            ! SD(1:NSD)
 5                      ! NRD
 10.0 90.0 /            ! RD(1:NRD)
 4                      ! NR
 0.5 2.0 /              ! R(1:NR) (km)
'CG'                    ! 'R/C/I/S'
 201                    ! NBeams
 -60.0 60.0 /           ! ALPHA1,2 (degrees)
 5.0 110.0 2.2          ! STEP (m), ZBOX (m), RBOX (km)
"""
