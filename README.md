<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">PySAL Spatial Analysis in DuckDB</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-pysal/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-pysal/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-pysal/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-pysal?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/pysal/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-pysal</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a></p>

**Spatial analysis in plain SQL.** `vgi-pysal` is a [VGI](https://github.com/query-farm/vgi-python)
worker that exposes [PySAL](https://pysal.org) — the Python Spatial Analysis
Library — to DuckDB. Build spatial weights, measure spatial autocorrelation
(Moran's I, LISA, Getis-Ord), classify choropleth maps, compute inequality
indices, and fit spatial regressions, all as ordinary table functions and
aggregates.

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/pysal/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'pysal' AS pysal (
  TYPE vgi,
  LOCATION 'uvx --from git+https://github.com/Query-farm/vgi-pysal@v0.2.1 vgi-pysal'
);

-- Spatial lag of columbus crime: join the row-standardised queen weights
-- edge list to the dataset and average each neighbourhood's neighbours'
-- crime; the five highest-lag neighbourhoods, with their own crime and
-- neighbour count
WITH c AS (
  SELECT id, crime FROM pysal.main.columbus()
)
SELECT w.focal::BIGINT AS id, own.crime AS crime,
  round(sum(w.weight * nb.crime), 2) AS neighbour_crime,
  count(*) AS neighbours
FROM pysal.main.weights(
  (SELECT id, geom FROM pysal.main.columbus()),
  w_type => 'queen',
  id => 'id'
) AS w
JOIN c AS own ON own.id = w.focal::BIGINT
JOIN c AS nb ON nb.id = w.neighbor::BIGINT
GROUP BY w.focal, own.crime
ORDER BY neighbour_crime DESC, id
LIMIT 5;

-- Profile local Moran crime clusters: join local_moran back to columbus by
-- id and compare average crime, income, and house value per cluster type
-- (high-high clusters are the poorer, lower-value neighbourhoods)
SELECT lm.cluster, count(*) AS neighbourhoods,
  round(avg(c.crime), 1) AS avg_crime, round(avg(c.inc), 1) AS avg_income,
  round(avg(c.hoval), 1) AS avg_house_value
FROM pysal.main.local_moran(
  (SELECT id, crime AS y, geom FROM pysal.main.columbus()),
  w_type => 'queen',
  id => 'id'
) AS lm
JOIN pysal.main.columbus() AS c USING (id)
GROUP BY lm.cluster
ORDER BY avg_crime DESC;

-- Average columbus crime per household-income quintile: classify income
-- with quantiles, join the classes back to the dataset by id, and aggregate
-- crime per class
SELECT q.class AS income_quintile,
  round(max(q.upper_bound), 2) AS income_upper_bound,
  count(*) AS neighbourhoods, round(avg(c.crime), 1) AS avg_crime
FROM pysal.main.quantiles(
  (SELECT id, inc AS y FROM pysal.main.columbus()),
  value => 'y',
  k => 5,
  id => 'id'
) AS q
JOIN pysal.main.columbus() AS c USING (id)
GROUP BY q.class
ORDER BY income_quintile;
```

## Documentation

- **[Orchard: PySAL Spatial Analysis](https://query.farm/products/orchard/connectors/pysal/)**: every function and table, with examples you can run, and setup for each way to run the worker (release binary, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/pysal/#catalog): the full list of functions and tables with their arguments and columns.
- [Executed notebooks](notebooks/README.md): worked analyses using the published worker.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## Development

```sh
make check   # everything CI runs: lint, unit tests, SQL tests, metadata lint
```

## Discover weight transforms

```sql
SELECT input_value, transform_code, description FROM pysal.main.weight_transforms ORDER BY input_value;
SELECT n FROM pysal.weights_summary((SELECT geom FROM pysal.columbus()), transform := ' ROW ');
```

The lookup comes from the runtime's alias map. `r`/`row`, `b`/`binary`,
`o`/`original`, `d` and `v` are accepted, ignoring case and surrounding whitespace.
These normalization rules are preserved; the argument is not restricted to an
exact, case-sensitive enum.

## License

MIT, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm).

Copyright 2026 Query Farm LLC - https://query.farm
