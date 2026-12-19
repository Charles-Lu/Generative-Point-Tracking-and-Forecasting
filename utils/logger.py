import numpy as np


class MetricLogger:
    def __init__(self):
        self.dict = {}

    def log(self, update_dict):
        for key in update_dict:
            if key not in self.dict:
                self.dict[key] = []
            value = update_dict[key]
            if isinstance(value, list):
                self.dict[key].extend(value)
            else:
                self.dict[key].append(value)

    def get_last(self, key):
        return self.dict[key][-1]

    def get_mean(self, key):
        return np.mean(self.dict[key])
