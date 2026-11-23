## hbo_bench (non-default hint sets, all dops)
| benchmark   |   queries |   pairs |   timeouts |   same_plan |   distinct_plans |   improvement |   regression |   safe |
|:------------|----------:|--------:|-----------:|------------:|-----------------:|--------------:|-------------:|-------:|
| JOB         |       113 |   43053 |      0.311 |       0.074 |            12306 |         0.106 |        0.548 |  0.346 |
| SQ          |        40 |   15240 |      0.309 |       0.027 |             6355 |         0.179 |        0.552 |  0.269 |
| TPCH        |        22 |    8382 |      0.337 |       0.15  |             1285 |         0.067 |        0.537 |  0.397 |

share of (query, dop) whose best hint set is >=1.2x faster:
| benchmark   |   share |
|:------------|--------:|
| JOB         |   0.478 |
| SQ          |   0.633 |
| TPCH        |   0.242 |

## SPQD
|                                          |          value |
|:-----------------------------------------|---------------:|
| templates                                |   87           |
| instances                                |    4.28878e+06 |
| instances_default_timed_out              |  101           |
| candidates_total                         | 6059           |
| candidates_per_template_median           |  100           |
| plan_cover_per_template_median           |    9           |
| executed_cells                           |    3.84441e+07 |
| nondefault_cells                         |    3.41555e+07 |
| nondefault_timed_out                     |    0.257       |
| nondefault_regression(>=1.2x or timeout) |    0.407       |
| nondefault_improvement(<=1/1.2)          |    0.247       |
| instances_best>=1.2x_faster_than_default |    0.554       |

## Eraser (Lero candidates vs PostgreSQL default)
|                    |   queries |   nondefault_plans |   regression |   improvement |
|:-------------------|----------:|-------------------:|-------------:|--------------:|
| ('job', 'test')    |       113 |               1095 |        0.411 |         0.136 |
| ('job', 'train')   |      1000 |               4533 |        0.461 |         0.068 |
| ('stats', 'test')  |       141 |                772 |        0.304 |         0.172 |
| ('stats', 'train') |       855 |               1772 |        0.346 |         0.244 |
| ('tpch', 'test')   |       140 |                212 |        0.099 |         0.175 |
| ('tpch', 'train')  |       700 |               1162 |        0.157 |         0.168 |

## Lehmann et al. JOB: LQO vs PostgreSQL on test queries (median over runs, all splits)
| method   |   test_queries |   regress>=1.2x |   improve>=1.2x |
|:---------|---------------:|----------------:|----------------:|
| Balsa    |            233 |           0.854 |           0.094 |
| Bao      |            290 |           0.203 |           0.128 |
| HybridQO |            233 |           0.116 |           0.167 |
| LEON     |            233 |           0.455 |           0.352 |
| Neo      |            233 |           0.485 |           0.215 |

## Lehmann et al. Stack: LQO vs PostgreSQL on test queries (median over runs, all splits)
| method   |   test_queries |   regress>=1.2x |   improve>=1.2x |
|:---------|---------------:|----------------:|----------------:|
| Balsa    |             61 |           1     |           0     |
| Bao      |             61 |           0.18  |           0.115 |
| HybridQO |             61 |           0.148 |           0.131 |
| LEON     |             61 |           0.443 |           0.049 |
| Neo      |             61 |           0.852 |           0.049 |

