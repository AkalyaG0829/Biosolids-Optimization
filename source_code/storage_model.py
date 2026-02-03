class STPStorage:
    def __init__(self, stp_id, capacity_tons):
        self.stp_id = stp_id
        self.capacity = capacity_tons
        self.level = 0.0

    def add(self, amount_tons):
        self.level = min(self.capacity, self.level + amount_tons)

    def remove(self, amount_tons):
        used = min(self.level, amount_tons)
        self.level -= used
        return used