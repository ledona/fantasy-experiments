# Expected Points Model

This folder contains the code/instructions for building the NFL EP (Expected Points) model.
The EP model predicts the next score that will happen in the half, by either team, based on the current state of the game in the current play. 

## Model Description
This is implemented as a multi category classifier over outcomes touchdown +7, field goal +3, safety +2, opponent safety −2, opponent field goal −3, opponent touchdown −7, no score before the half ends 0.

Model inputs are:
- down
- yards to go
- 1st down/goal to go flag for the outcome of getting the yards to go
- yard line (int 99-1 for yards to a score)
- seconds left in the half
- score difference
- timeouts for each team
- wind speed

All down and distance plays are included (exclude plays that do not have a down+distance, e.g. xp try and 2pt try)

# Input Data Generation
1. Export PBP data 
```
# cli command to export play by play data. Followed by an example
# pbp-export.sc HIST-SCORED-DB StartSeason-LastSeason \
#     --nfl_kaggle_dir KAGGLE-DATA-DIR
#     --msf_cache_filename HIST-CACHE-FILE
#     --out PBP-OUTPUT-FILE

pbp-export.sc nfl.hist.2009-2025.scored.db 2021-2022 \
    --msf_cache_filename nfl.hist-cache.2026.sqlite
    --nfl_kaggle_dir /fantasy/nfl-kaggle-data
    --out test-pbp-export.parquet
```

2. Transform the data to model input data
```
/fantasy-experiments/nfl-ep-model/pbp-to-ep-xform.py \
    /fantasy/nfl.hist.2009-2025.scored.db \
    /fantasy-isync/fantasy-data/historic/nfl/nfl-pbp-export.2010-2025.parquet \
    ep-training-data.csv --seasons 2010-2025
```
3. Train the model
```
/fantasy-experiments/nfl-ep-model/train.py \
    /fantasy-isync/fantasy-data/historic/nfl/ep-training-data.csv \
    nfl-ep-model.pkl --fit_time 600
```
4. Save the model for use by the platform
`mv /fantasy-experiments/nfl-ep-model/nfl-ep-model.pkl /fantasy-isync/fantasy-modeling`