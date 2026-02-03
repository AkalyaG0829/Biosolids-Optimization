def nitrogen_loss_fraction(rainfall_mm):
    if rainfall_mm <= 20:
        return 0.0
    elif rainfall_mm <= 40:
        return 0.20
    else:
        return 0.40

def rain_lock(forecast_mm_series, threshold_mm=30.0):
    return (forecast_mm_series > threshold_mm).any()