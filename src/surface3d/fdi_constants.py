"""FDI Dental Notation Constants, Names, and Visual Color Palettes."""

from __future__ import annotations

# FDI Two-Digit Notation Lists
UPPER_TEETH_FDI: list[int] = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
LOWER_TEETH_FDI: list[int] = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]
ALL_TEETH_FDI: list[int] = UPPER_TEETH_FDI + LOWER_TEETH_FDI

FDI_TO_LABEL: dict[int, int] = {fdi: idx + 1 for idx, fdi in enumerate(ALL_TEETH_FDI)}
LABEL_TO_FDI: dict[int, int] = {v: k for k, v in FDI_TO_LABEL.items()}

# Canonical 7 Viewpoints (Elevation, Azimuth in degrees) matching 3DTeethSAM
CANONICAL_VIEWS: list[list[float]] = [
    [10.0, 0.0],    # View 0: Frontal buccal
    [10.0, 45.0],   # View 1: Buccal right (Q1 / Q4)
    [10.0, 315.0],  # View 2: Buccal left  (Q2 / Q3)
    [320.0, 0.0],   # View 3: Lingual / palatal
    [315.0, 45.0],  # View 4: Lingual right
    [315.0, 315.0], # View 5: Lingual left
    [60.0, 0.0],    # View 6: Occlusal biting surface
]

# View classification mapping to closest canonical view
VIEW_NAME_TO_CANONICAL_INDEX: dict[str, int] = {
    "front": 0,
    "buccal_right": 1,
    "right": 1,
    "buccal_left": 2,
    "left": 2,
    "lingual": 3,
    "palatal": 3,
    "upper": 6,     # Occlusal upper
    "lower": 6,     # Occlusal lower
    "occlusal": 6,
}

# Tooth Anatomical Names
FDI_NAMES: dict[int, str] = {
    18: "Maxillary Right 3rd Molar",
    17: "Maxillary Right 2nd Molar",
    16: "Maxillary Right 1st Molar",
    15: "Maxillary Right 2nd Premolar",
    14: "Maxillary Right 1st Premolar",
    13: "Maxillary Right Canine",
    12: "Maxillary Right Lateral Incisor",
    11: "Maxillary Right Central Incisor",
    21: "Maxillary Left Central Incisor",
    22: "Maxillary Left Lateral Incisor",
    23: "Maxillary Left Canine",
    24: "Maxillary Left 1st Premolar",
    25: "Maxillary Left 2nd Premolar",
    26: "Maxillary Left 1st Molar",
    27: "Maxillary Left 2nd Molar",
    28: "Maxillary Left 3rd Molar",
    48: "Mandibular Right 3rd Molar",
    47: "Mandibular Right 2nd Molar",
    46: "Mandibular Right 1st Molar",
    45: "Mandibular Right 2nd Premolar",
    44: "Mandibular Right 1st Premolar",
    43: "Mandibular Right Canine",
    42: "Mandibular Right Lateral Incisor",
    41: "Mandibular Right Central Incisor",
    31: "Mandibular Left Central Incisor",
    32: "Mandibular Left Lateral Incisor",
    33: "Mandibular Left Canine",
    34: "Mandibular Left 1st Premolar",
    35: "Mandibular Left 2nd Premolar",
    36: "Mandibular Left 1st Molar",
    37: "Mandibular Left 2nd Molar",
    38: "Mandibular Left 3rd Molar",
}

# Harmonized Clinical Color Palette (RGB float [0, 1] and RGB int [0, 255])
FDI_COLORS_RGB255: dict[int, tuple[int, int, int]] = {
    # Upper Right (Quadrant 1)
    18: (120, 20, 130),
    17: (160, 50, 180),
    16: (110, 70, 190),
    15: (60, 90, 210),
    14: (30, 150, 245),
    13: (0, 190, 220),
    12: (0, 185, 130),
    11: (60, 190, 70),
    # Upper Left (Quadrant 2)
    21: (130, 205, 80),
    22: (210, 225, 50),
    23: (255, 235, 40),
    24: (255, 175, 20),
    25: (255, 130, 0),
    26: (245, 80, 40),
    27: (225, 30, 90),
    28: (180, 20, 100),
    # Lower Left (Quadrant 3)
    31: (120, 210, 90),
    32: (190, 230, 60),
    33: (245, 220, 30),
    34: (245, 160, 20),
    35: (240, 110, 20),
    36: (230, 60, 50),
    37: (200, 30, 100),
    38: (160, 20, 120),
    # Lower Right (Quadrant 4)
    48: (100, 20, 140),
    47: (140, 40, 190),
    46: (90, 70, 200),
    45: (50, 100, 220),
    44: (20, 160, 240),
    43: (0, 200, 210),
    42: (0, 190, 140),
    41: (50, 200, 80),
}

GINGIVA_COLOR_RGB255: tuple[int, int, int] = (220, 150, 175) # Natural gingival pink
CARIES_FAULT_COLOR_RGB255: tuple[int, int, int] = (231, 76, 60) # High-visibility diagnostic red (pathology)
HEALTHY_TOOTH_COLOR_RGB255: tuple[int, int, int] = (46, 204, 113) # Clinical diagnostic green (healthy)
DENTIN_COLOR_RGB255: tuple[int, int, int] = (238, 206, 130) # Warm anatomical ivory/gold
PULP_COLOR_RGB255: tuple[int, int, int] = (220, 45, 55) # Anatomical pulp chamber crimson
