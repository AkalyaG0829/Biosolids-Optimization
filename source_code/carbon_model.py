def synthetic_offset_credit(effective_n_kg, credit_factor):
    return effective_n_kg * credit_factor

def soc_gain_credit(biosolid_kg, soc_factor):
    return biosolid_kg * soc_factor

def transport_emission_km(km, emission_factor):
    return km * emission_factor

def leaching_penalty(excess_n_kg, penalty_factor):
    return excess_n_kg * penalty_factor

def overflow_penalty(excess_tons, penalty_per_ton):
    return excess_tons * penalty_per_ton