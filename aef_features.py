"""Annual AlphaEarth embeddings and tabular joins."""

import ee

AEF_COLLECTION = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
AEF_FEATURES = [f"A{i:02d}" for i in range(64)]


def annual_embeddings(year, bounds):
    for candidate in range(year, 2016, -1):
        start = ee.Date.fromYMD(candidate, 1, 1)
        collection = (ee.ImageCollection(AEF_COLLECTION).filterBounds(bounds)
                      .filterDate(start, start.advance(1, "year")))
        if collection.size().getInfo():
            return collection.mosaic().select(AEF_FEATURES), candidate
    raise ValueError(f"No annual embeddings available at or before {year}")


def join_features(samples, embeddings):
    keys = ["sample_id", "year"]
    if embeddings.duplicated(keys).any():
        raise ValueError("Embedding keys must be unique by sample_id and year")
    return samples.merge(embeddings[keys + AEF_FEATURES], on=keys,
                         how="left", validate="many_to_one")
