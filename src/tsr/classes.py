"""Official 43-class GTSRB taxonomy (class id -> human readable name)."""

CLASS_NAMES = [
    "Speed limit (20km/h)",
    "Speed limit (30km/h)",
    "Speed limit (50km/h)",
    "Speed limit (60km/h)",
    "Speed limit (70km/h)",
    "Speed limit (80km/h)",
    "End of speed limit (80km/h)",
    "Speed limit (100km/h)",
    "Speed limit (120km/h)",
    "No passing",
    "No passing for vehicles over 3.5 t",
    "Right-of-way at the next intersection",
    "Priority road",
    "Yield",
    "Stop",
    "No vehicles",
    "Vehicles over 3.5 t prohibited",
    "No entry",
    "General caution",
    "Dangerous curve to the left",
    "Dangerous curve to the right",
    "Double curve",
    "Bumpy road",
    "Slippery road",
    "Road narrows on the right",
    "Road work",
    "Traffic signals",
    "Pedestrians",
    "Children crossing",
    "Bicycles crossing",
    "Beware of ice/snow",
    "Wild animals crossing",
    "End of all speed and passing limits",
    "Turn right ahead",
    "Turn left ahead",
    "Ahead only",
    "Go straight or right",
    "Go straight or left",
    "Keep right",
    "Keep left",
    "Roundabout mandatory",
    "End of no passing",
    "End of no passing by vehicles over 3.5 t",
]

assert len(CLASS_NAMES) == 43

# Sign families (German road-sign regulation), used for grouping and colour coding in the UI.
CATEGORIES = {
    "Speed limit": [0, 1, 2, 3, 4, 5, 7, 8],
    "Prohibitory": [9, 10, 15, 16, 17],
    "Warning": [11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
    "Mandatory": [33, 34, 35, 36, 37, 38, 39, 40],
    "Priority": [12, 13, 14],
    "End of restriction": [6, 32, 41, 42],
}
CLASS_CATEGORY = {cid: cat for cat, ids in CATEGORIES.items() for cid in ids}
assert len(CLASS_CATEGORY) == 43
