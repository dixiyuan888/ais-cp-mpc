"""Study area, time discretisation, data cleaning, encounter definition, conformal and planner parameters."""
from dataclasses import dataclass, field

NM = 1852.0
KN = NM / 3600.0


@dataclass(frozen=True)
class Config:
    bbox_lat: tuple = (55.30, 56.20)
    bbox_lon: tuple = (12.35, 13.05)
    ref_lat: float = 55.75
    ref_lon: float = 12.70

    resample_s: int = 30
    history_steps: int = 20
    horizon_steps: int = 20

    mobile_types: tuple = ("Class A",)
    min_sog_kn: float = 2.0
    max_sog_kn: float = 40.0
    max_implied_speed_kn: float = 50.0
    gap_split_s: int = 600

    enc_range_nm: float = 3.0
    enc_dcpa_nm: float = 1.0
    enc_tcpa_max_s: float = 1200.0
    head_on_deg: float = 6.0

    alpha: float = 0.05
    min_group_cal: int = 50

    d_safe_nm: float = 0.25

    hash_salt: str = "path-planning-topic-2026"

    columns: dict = field(default_factory=lambda: {
        "timestamp": "# Timestamp",
        "mobile": "Type of mobile",
        "mmsi": "MMSI",
        "lat": "Latitude",
        "lon": "Longitude",
        "sog": "SOG",
        "cog": "COG",
        "heading": "Heading",
        "ship_type": "Ship type",
        "length": "Length",
    })
    timestamp_format: str = "%d/%m/%Y %H:%M:%S"


CFG = Config()
