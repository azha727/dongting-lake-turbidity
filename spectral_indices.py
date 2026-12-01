"""Sentinel-2 predictors used by the turbidity RF."""

BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11"]
INDICES = ["FAI", "NDSSI", "NIR_red_ratio", "NDWI", "B6_B4_ratio", "Gitelson_3BDA"]
SPECTRAL_FEATURES = INDICES + BANDS


def add_indices(image):
    eps = 1e-6
    red, nir = image.select("B4"), image.select("B8")
    b5, b6, swir = image.select("B5"), image.select("B6"), image.select("B11")
    baseline = b6.add(swir.subtract(b6).multiply((832.8 - 740.5) / (1613.7 - 740.5)))
    indices = [
        nir.subtract(baseline).rename("FAI"),
        image.select("B2").subtract(nir).divide(image.select("B2").add(nir).add(eps)).rename("NDSSI"),
        nir.divide(red.add(eps)).rename("NIR_red_ratio"),
        image.normalizedDifference(["B3", "B8"]).rename("NDWI"),
        b6.divide(red.add(eps)).rename("B6_B4_ratio"),
        red.add(eps).pow(-1).subtract(b5.add(eps).pow(-1)).multiply(b6).rename("Gitelson_3BDA"),
    ]
    return image.addBands(indices).select(SPECTRAL_FEATURES)
