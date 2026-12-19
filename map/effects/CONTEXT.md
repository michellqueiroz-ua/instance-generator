# Effects - if you change X, open these cards

A catalog, not a copy: each row names the cards whose "If you change this" you must read. If a row and a card disagree, fix the card.

| If you change | Open | Watch for |
|---|---|---|
| `Network` fields or `network_class.py` | [Network](../objects/network/network.md), [build a network](../processes/build-network.md) | old pickles on disk and on HPC must still unpickle |
| how stops are fetched or filtered | [bus stations](../objects/network/bus-stations.md), [distance matrix](../objects/network/distance-matrix.md) | station indices in instance files shift |
| speeds or `max_speed_factor` | [speed info](../objects/network/speed-info.md) | only new networks change; old pickles keep old speeds |
| a config key | [instance config](../objects/config/instance-config.md), [generate an instance](../processes/generate-instance.md), [attribute library](../objects/app/attribute-library.md) | update schema, `docs/CONFIG_REFERENCE.md` and the app form together |
| attribute drawing, seeds or replica loop | [passenger request](../objects/requests/passenger-request.md), [generate requests](../processes/generate-requests.md), [Instance](../objects/config/instance.md) | reproducibility tests; outputs differ from published instances |
| dynamism fitting | [dynamism](../objects/metrics/dynamism.md) | instances made before PR 114 have the old bug |
| output file names or folders | [instance files](../objects/outputs/instance-files.md), [compute metrics](../processes/compute-metrics.md), [app core](../objects/app/app-core.md) | `--skip-existing`, app instance discovery, features.csv keys, HPC scripts |
| CSV column order | [instance files](../objects/outputs/instance-files.md) | the C++ solver parser expects a fixed ODBRP order |
| ISA features | [ISA features](../objects/metrics/isa-features.md) | `src/isa_pipeline.py`; see `isa-features-plan-implementation/START_HERE.md` |
| CLI arguments | [reqreate command](../objects/config/cli.md), [run from the app](../processes/run-from-app.md) | the job queue builds the command line; smoke-test workflow |
| anything that saves a map | [map attribution](../objects/outputs/map-attribution.md) | ODbL credit must stay |

## Pointing in from outside the repo

Nothing inside the tree names these, so they break silently:

- HPC job scripts (DTU) hardcode paths into this repo (confirmed by the owner 2026-12-08). Update them with the next job when a path moves.
- Pickled networks and `.param.class.pkl` files on disk and on HPC depend on class and attribute names.
- The C++ solver reads the instance CSV and stations CSV by column order.
