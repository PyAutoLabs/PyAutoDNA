# PyAutoReduce dependency stack: December 2026

Status: record of current declarations and one observed environment. No validation or promotion is recorded here.
Review date: 2027-03-31. Owner: PyAutoBrain; validation authority: PyAutoHeart.
Source of truth for requirements: `PyAutoReduce/pyproject.toml`.

## What each install brings

| Install | Packages | Why it is separate |
|---|---|---|
| base | numpy, astropy, astroquery, photutils, PyYAML, matplotlib | Enough to import the library and read its outputs. No JAX. |
| `hst` | drizzlepac, spherical_geometry, tweakwcs, drizzle | The STScI stack is heavy and pins its own dependencies. |
| `keck` | pykoa, drizzle | Archive access and resampling for NIRC2. |
| `psf` | psfr, stpsf | Extra PSF back-ends. Source-only packages. |
| `starred` | starred-astro | GPL-3.0-or-later, and it needs JAX. |
| `frames` | deepCR | Cosmic-ray masks. It needs torch. Source-only. |

`jwst` is not declared by any extra. JWST reductions need it installed separately.

## Two deliberate caps

Both are in the `hst` extra (PyAutoReduce#127):

- **`spherical_geometry<1.4`**: `stsci.skypac` 1.0.12, the newest release on 2026-12-22, calls
  `SphericalPolygon.iter_polygons_flat()`, which 1.4.0 removed. drizzlepac catches the error and quietly uses a
  different sky subtraction. PyAutoReduce now stops with an error if that happens.
- **`tweakwcs<0.9.1`**: 0.9.1 and later need `spherical_geometry>=1.4`.

Lift them together when a skypac release works with spherical_geometry 1.4. `exemptions.yaml` keeps both out of the
stale-cap report until the review date.

## Observed environment

Local development, Python 3.13, 2026-12-22. This shows what was installed. It does not certify the combination.

numpy 2.5.4, astropy 8.0.2, astroquery 0.4.11, photutils 3.1.1, matplotlib 3.11.2, drizzlepac 3.11.0,
spherical_geometry 1.3.5, tweakwcs 0.9.0, drizzle 3.0.0, stsci.skypac 1.0.12, pykoa 1.7.2, psfr 0.1.1,
stpsf 2.3.0, starred-astro 1.7.1, deepCR 0.3.1, crds 14.1.0.

## Open

Phase 9b of the data-reduction epic decides whether `autonerves` becomes a dependency. It would bring JAX into the
base install.
