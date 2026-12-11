# NeDO V2 Benchmark Report (`bench_v2.0`)

- **GPU**: `NVIDIA GB10` | **Git**: `7bdef1fd2c8f` | **Stage**: `1` | **Budget**: `K=15`

## 1. Float64 Certified References
| Scene | Contract | Status | `init_pen` | `pen/tun` | `max|g|_inf` | `mono` | `ref_sha256` |
|---|---|---|---:|---|---:|---:|---|
| `canary_se3_free` | `coupled_smooth` | **CERTIFIED** | 0 | 0/0 | 3.54e-10 | 1.00 | `6eded97f8539` |
| `canary_equilibrium` | `coupled_smooth` | **CERTIFIED** | 0 | 0/0 | 7.83e-11 | 1.00 | `8aeaf46b7e1a` |
| `canary_mild_contact` | `ipc` | **CERTIFIED** | 0 | 0/0 | 6.70e-09 | 1.00 | `77613b5d6043` |
| `canary_impossible_jam` | `ipc` | **CERTIFIED** | 0 | 0/0 | 3.05e-08 | 1.00 | `f720ae8a030c` |
| `spec_hetero_beam` | `coupled_smooth` | **CERTIFIED** | 0 | 0/0 | 3.40e-03 | 1.00 | `b5b9d04d37cf` |
| `cnt_bilateral_pinch` | `ipc` | **CERTIFIED** | 0 | 0/0 | 7.72e-09 | 1.00 | `e9893d74d179` |
| `cnt_narrow_slide` | `ipc` | **CERTIFIED** | 0 | 0/0 | 1.48e-09 | 1.00 | `bd051129b817` |
| `cnt_rod_cross` | `ipc_rod_ee` | **CERTIFIED** | 0 | 0/0 | 7.88e-07 | 1.00 | `24b01d5fc53e` |

## 2. Two-Stage Gate & Per-Group Geometric Means
| Solver | Stage 1 Gate | Tier 0 | IPC 0-Pen | Non-Freeze | `spec_lock` GM | `contact_filter` GM | vs PCG (`spec/cnt`) | vs Newton (`spec/cnt`) |
|---|---|---|---|---|---:|---:|---|---|
| `baseline_block_jacobi_pcg` | **FAIL** | FAIL | PASS | PASS | 3.796e-03 | 4.294e-05 | 1.00x / 1.00x | 3796.15x / 42.94x |
| `baseline_damped_newton_ccd` | **PASS** | PASS | PASS | PASS | 1.000e-06 | 1.000e-06 | 0.00x / 0.02x | 1.00x / 1.00x |
| `foundation_v2_w128` | **FAIL** | FAIL | PASS | PASS | 3.310e-03 | 1.461e+02 | 0.87x / 3402359.82x | 3309.76x / 146091467.42x |

## 3. Per-Scene Protocol A, Protocol B & DAT Diagnostics
### `baseline_block_jacobi_pcg`
| Scene | A: `relE_gap` | A: `||g||_D` | A: `ms` | B: `pen/tun` | B: `disp` | DAT `clip` / `w_N` / `w_T` / `dE+` / `ref` |
|---|---:|---:|---:|---|---:|---|
| `canary_se3_free` | 6.147e-04 | 4.753e-05 | 36.58 | 0/0 | 1.023 | — |
| `canary_equilibrium` | 1.661e-05 | 9.176e-07 | 29.22 | 0/0 | 6.308 | — |
| `canary_mild_contact` | 1.664e-06 | 1.003e-05 | 88.73 | 0/0 | 1.083 | 0.00 / 0.00 / 0.00 / 7.67e-07 / 75 |
| `canary_impossible_jam` | 6.387e-09 | 4.703e-06 | 155.35 | 0/0 | 41.030 | 0.00 / 0.00 / 0.00 / -1.00e-04 / 75 |
| `spec_hetero_beam` | 3.796e-03 | 9.143e-04 | 16.85 | — | — | — |
| `cnt_bilateral_pinch` | 3.468e-07 | 3.676e-07 | 131.75 | — | — | 0.00 / 0.00 / 0.00 / 2.88e-05 / 105 |
| `cnt_narrow_slide` | 0.000e+00 | 4.439e-05 | 106.91 | — | — | 0.00 / 0.00 / 0.00 / 1.60e-04 / 105 |
| `cnt_rod_cross` | 7.917e-02 | 9.247e-05 | 106.31 | — | — | 0.00 / 0.00 / 0.00 / 9.96e-05 / 0 |

### `baseline_damped_newton_ccd`
| Scene | A: `relE_gap` | A: `||g||_D` | A: `ms` | B: `pen/tun` | B: `disp` | DAT `clip` / `w_N` / `w_T` / `dE+` / `ref` |
|---|---:|---:|---:|---|---:|---|
| `canary_se3_free` | 3.900e-08 | 3.876e-07 | 927.36 | 0/0 | 1.000 | — |
| `canary_equilibrium` | 1.343e-05 | 6.056e-07 | 1228.06 | 0/0 | 0.008 | — |
| `canary_mild_contact` | 1.660e-06 | 1.368e-08 | 1823.57 | 0/0 | 1.000 | 0.00 / 0.00 / 0.00 / 1.15e-06 / 75 |
| `canary_impossible_jam` | 1.941e-09 | 1.465e-06 | 1398.57 | 0/0 | 1.086 | 0.00 / 0.00 / 0.00 / -1.00e-04 / 75 |
| `spec_hetero_beam` | 1.721e-09 | 2.963e-05 | 2256.32 | — | — | — |
| `cnt_bilateral_pinch` | 2.902e-08 | 1.596e-08 | 3316.64 | — | — | 0.00 / 0.00 / 0.00 / 2.88e-05 / 105 |
| `cnt_narrow_slide` | 0.000e+00 | 4.096e-08 | 2067.08 | — | — | 0.00 / 0.00 / 0.00 / 1.64e-04 / 105 |
| `cnt_rod_cross` | 9.222e-08 | 2.102e-06 | 3567.87 | — | — | 0.00 / 0.00 / 0.00 / 1.12e-04 / 0 |

### `foundation_v2_w128`
| Scene | A: `relE_gap` | A: `||g||_D` | A: `ms` | B: `pen/tun` | B: `disp` | DAT `clip` / `w_N` / `w_T` / `dE+` / `ref` |
|---|---:|---:|---:|---|---:|---|
| `canary_se3_free` | 1.100e-03 | 9.740e-05 | 32.04 | 0/0 | 1.016 | — |
| `canary_equilibrium` | 1.295e+03 | 1.626e-03 | 10.77 | 0/0 | 153353.435 | — |
| `canary_mild_contact` | 4.840e+02 | 3.713e-03 | 28.77 | 0/0 | 1.118 | 0.11 / 0.34 / 0.05 / -1.91e-04 / 71 |
| `canary_impossible_jam` | 3.144e+04 | 2.623e-02 | 36.33 | 0/0 | 2759.491 | 0.41 / 0.44 / 0.05 / -3.54e-03 / 75 |
| `spec_hetero_beam` | 3.310e-03 | 5.072e-03 | 9.85 | — | — | — |
| `cnt_bilateral_pinch` | 4.040e+01 | 5.852e-04 | 40.96 | — | — | 0.05 / 0.25 / 0.18 / 1.88e-05 / 105 |
| `cnt_narrow_slide` | 6.132e+04 | 3.275e-02 | 38.64 | — | — | 0.35 / 0.36 / 0.14 / -4.83e-03 / 105 |
| `cnt_rod_cross` | 1.259e+00 | 1.567e-03 | 99.56 | — | — | 0.00 / 0.05 / 0.04 / 3.85e-05 / 0 |

