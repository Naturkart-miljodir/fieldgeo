"""Sentinel-specific collection mappings for CDSE translation.

This module contains detailed mappings for all Sentinel missions (1, 2, 3, 5P, 6)
including all product types, processing levels, and timeliness options.
"""

from typing import ClassVar

# Product-specific mappings for Sentinel-1
SENTINEL1_MAPPINGS: ClassVar[dict[str, str]] = {
    "sentinel-1-grd": "sentinel-1-grd",
    "sentinel-1-slc": "sentinel-1-grd",  # Currently only GRD available in CDSE
    "sentinel-1-ocn": "sentinel-1-grd",
    "sentinel-1-raw": "sentinel-1-grd",
    "sentinel-1-rtc": "sentinel-1-rtc",
    "s1-grd": "sentinel-1-grd",
    "s1-slc": "sentinel-1-grd",
    "s1-ocn": "sentinel-1-grd",
    "s1-rtc": "sentinel-1-rtc",
}

# Product-specific mappings for Sentinel-2
SENTINEL2_MAPPINGS: ClassVar[dict[str, str]] = {
    "sentinel-2-l1c": "sentinel-2-l1c",
    "sentinel-2-l2a": "sentinel-2-l2a",
    "s2-l1c": "sentinel-2-l1c",
    "s2-l2a": "sentinel-2-l2a",
    "sentinel-2-level-1c": "sentinel-2-l1c",
    "sentinel-2-level-2a": "sentinel-2-l2a",
}

# Product-specific mappings for Sentinel-3
SENTINEL3_MAPPINGS: ClassVar[dict[str, str]] = {
    # OLCI products - NRT (Near Real-Time)
    "sentinel-3-olci-1-efr-nrt": "sentinel-3-olci-1-efr-nrt",
    "sentinel-3-olci-1-err-nrt": "sentinel-3-olci-1-err-nrt",
    "sentinel-3-olci-2-lfr-nrt": "sentinel-3-olci-2-lfr-nrt",
    "sentinel-3-olci-2-lrr-nrt": "sentinel-3-olci-2-lrr-nrt",
    "sentinel-3-olci-2-wfr-nrt": "sentinel-3-olci-2-wfr-nrt",
    "sentinel-3-olci-2-wrr-nrt": "sentinel-3-olci-2-wrr-nrt",
    # OLCI products - NTC (Non-Time Critical)
    "sentinel-3-olci-1-efr-ntc": "sentinel-3-olci-1-efr-ntc",
    "sentinel-3-olci-1-err-ntc": "sentinel-3-olci-1-err-ntc",
    "sentinel-3-olci-2-lfr-ntc": "sentinel-3-olci-2-lfr-ntc",
    "sentinel-3-olci-2-lrr-ntc": "sentinel-3-olci-2-lrr-ntc",
    "sentinel-3-olci-2-wfr-ntc": "sentinel-3-olci-2-wfr-ntc",
    "sentinel-3-olci-2-wrr-ntc": "sentinel-3-olci-2-wrr-ntc",
    # SLSTR products - NRT (Near Real-Time)
    "sentinel-3-sl-1-rbt-nrt": "sentinel-3-sl-1-rbt-nrt",
    "sentinel-3-sl-2-lst-nrt": "sentinel-3-sl-2-lst-nrt",
    "sentinel-3-sl-2-frp-nrt": "sentinel-3-sl-2-frp-nrt",
    "sentinel-3-sl-2-wst-nrt": "sentinel-3-sl-2-wst-nrt",
    # SLSTR products - NTC (Non-Time Critical)
    "sentinel-3-sl-1-rbt-ntc": "sentinel-3-sl-1-rbt-ntc",
    "sentinel-3-sl-2-lst-ntc": "sentinel-3-sl-2-lst-ntc",
    "sentinel-3-sl-2-frp-ntc": "sentinel-3-sl-2-frp-ntc",
    "sentinel-3-sl-2-wst-ntc": "sentinel-3-sl-2-wst-ntc",
    # SRAL products - NRT (Near Real-Time)
    "sentinel-3-sr-1-sra-nrt": "sentinel-3-sr-1-sra-nrt",
    "sentinel-3-sr-2-lan-nrt": "sentinel-3-sr-2-lan-nrt",
    "sentinel-3-sr-2-wat-nrt": "sentinel-3-sr-2-wat-nrt",
    # SRAL products - NTC (Non-Time Critical)
    "sentinel-3-sr-1-sra-ntc": "sentinel-3-sr-1-sra-ntc",
    "sentinel-3-sr-2-lan-ntc": "sentinel-3-sr-2-lan-ntc",
    "sentinel-3-sr-2-wat-ntc": "sentinel-3-sr-2-wat-ntc",
    # SRAL enhanced products - NTC
    "sentinel-3-sr-1-sra-a-ntc": "sentinel-3-sr-1-sra-a-ntc",
    "sentinel-3-sr-1-sra-bs-ntc": "sentinel-3-sr-1-sra-bs-ntc",
    # SYNERGY products - STC (Short Time Critical)
    "sentinel-3-syn-2-syn-stc": "sentinel-3-syn-2-syn-stc",
    "sentinel-3-syn-2-v10-stc": "sentinel-3-syn-2-v10-stc",
    "sentinel-3-syn-2-vg1-stc": "sentinel-3-syn-2-vg1-stc",
    "sentinel-3-syn-2-vgp-stc": "sentinel-3-syn-2-vgp-stc",
    # SYNERGY products - NTC (Non-Time Critical)
    "sentinel-3-syn-1-syn-ntc": "sentinel-3-syn-1-syn-ntc",
    "sentinel-3-syn-2-syn-ntc": "sentinel-3-syn-2-syn-ntc",
    "sentinel-3-syn-2-v10-ntc": "sentinel-3-syn-2-v10-ntc",
    "sentinel-3-syn-2-vg1-ntc": "sentinel-3-syn-2-vg1-ntc",
    "sentinel-3-syn-2-vgp-ntc": "sentinel-3-syn-2-vgp-ntc",
    # New enhanced land products - NTC
    "sentinel-3-olci-2-otci-ntc": "sentinel-3-olci-2-otci-ntc",
    "sentinel-3-olci-2-ogvi-ntc": "sentinel-3-olci-2-ogvi-ntc",
    # New aerosol products - NRT
    "sentinel-3-syn-2-aod-nrt": "sentinel-3-syn-2-aod-nrt",
    # Additional OLCI atmospheric products - NTC
    "sentinel-3-olci-2-iga-ntc": "sentinel-3-olci-2-iga-ntc",
    "sentinel-3-olci-2-iwv-ntc": "sentinel-3-olci-2-iwv-ntc",
    "sentinel-3-olci-2-par-ntc": "sentinel-3-olci-2-par-ntc",
    "sentinel-3-olci-2-rc-ntc": "sentinel-3-olci-2-rc-ntc",
    # Additional SYNERGY aerosol products - NTC
    "sentinel-3-syn-2-aod-ntc": "sentinel-3-syn-2-aod-ntc",
    "sentinel-3-syn-2-aer-ntc": "sentinel-3-syn-2-aer-ntc",
    # Marine color products - NTC
    "sentinel-3-olci-2-chl-ntc": "sentinel-3-olci-2-chl-ntc",
    "sentinel-3-olci-2-tsm-ntc": "sentinel-3-olci-2-tsm-ntc",
    # Simplified aliases
    "s3-olci": "sentinel-3-olci-1-efr-nrt",
    "s3-slstr": "sentinel-3-sl-1-rbt-nrt",
    "s3-sral": "sentinel-3-sr-1-sra-nrt",
    "s3-synergy": "sentinel-3-syn-2-syn-stc",
    "s3-olci-ntc": "sentinel-3-olci-1-efr-ntc",
    "s3-slstr-ntc": "sentinel-3-sl-1-rbt-ntc",
    "s3-sral-ntc": "sentinel-3-sr-1-sra-ntc",
    "s3-synergy-ntc": "sentinel-3-syn-2-syn-ntc",
}

# Product-specific mappings for Sentinel-5P
SENTINEL5P_MAPPINGS: ClassVar[dict[str, str]] = {
    # Level 2 atmospheric products - OFFL (Offline)
    "sentinel-5p-l2-no2-offl": "sentinel-5p-l2-no2-offl",
    "sentinel-5p-l2-o3-offl": "sentinel-5p-l2-o3-offl",
    "sentinel-5p-l2-so2-offl": "sentinel-5p-l2-so2-offl",
    "sentinel-5p-l2-ch4-offl": "sentinel-5p-l2-ch4-offl",
    "sentinel-5p-l2-co-offl": "sentinel-5p-l2-co-offl",
    "sentinel-5p-l2-hcho-offl": "sentinel-5p-l2-hcho-offl",
    "sentinel-5p-l2-aer-ai-offl": "sentinel-5p-l2-aer-ai-offl",
    "sentinel-5p-l2-aer-lh-offl": "sentinel-5p-l2-aer-lh-offl",
    "sentinel-5p-l2-cloud-offl": "sentinel-5p-l2-cloud-offl",
    "sentinel-5p-l2-o3-pr-offl": "sentinel-5p-l2-o3-pr-offl",
    "sentinel-5p-l2-o3-tcl-offl": "sentinel-5p-l2-o3-tcl-offl",
    # Level 2 atmospheric products - NRTI (Near Real-Time)
    "sentinel-5p-l2-no2-nrti": "sentinel-5p-l2-no2-nrti",
    "sentinel-5p-l2-o3-nrti": "sentinel-5p-l2-o3-nrti",
    "sentinel-5p-l2-so2-nrti": "sentinel-5p-l2-so2-nrti",
    "sentinel-5p-l2-ch4-nrti": "sentinel-5p-l2-ch4-nrti",
    "sentinel-5p-l2-co-nrti": "sentinel-5p-l2-co-nrti",
    "sentinel-5p-l2-hcho-nrti": "sentinel-5p-l2-hcho-nrti",
    "sentinel-5p-l2-aer-ai-nrti": "sentinel-5p-l2-aer-ai-nrti",
    "sentinel-5p-l2-aer-lh-nrti": "sentinel-5p-l2-aer-lh-nrti",
    "sentinel-5p-l2-cloud-nrti": "sentinel-5p-l2-cloud-nrti",
    # Level 2 atmospheric products - RPRO (Reprocessed)
    "sentinel-5p-l2-no2-rpro": "sentinel-5p-l2-no2-rpro",
    "sentinel-5p-l2-o3-rpro": "sentinel-5p-l2-o3-rpro",
    "sentinel-5p-l2-so2-rpro": "sentinel-5p-l2-so2-rpro",
    "sentinel-5p-l2-ch4-rpro": "sentinel-5p-l2-ch4-rpro",
    "sentinel-5p-l2-co-rpro": "sentinel-5p-l2-co-rpro",
    "sentinel-5p-l2-hcho-rpro": "sentinel-5p-l2-hcho-rpro",
    "sentinel-5p-l2-aer-ai-rpro": "sentinel-5p-l2-aer-ai-rpro",
    "sentinel-5p-l2-aer-lh-rpro": "sentinel-5p-l2-aer-lh-rpro",
    "sentinel-5p-l2-cloud-rpro": "sentinel-5p-l2-cloud-rpro",
    "sentinel-5p-l2-o3-pr-rpro": "sentinel-5p-l2-o3-pr-rpro",
    "sentinel-5p-l2-o3-tcl-rpro": "sentinel-5p-l2-o3-tcl-rpro",
    # Level 2 normalized radiance products - OFFL
    "sentinel-5p-l2-np-bd3-offl": "sentinel-5p-l2-np-bd3-offl",
    "sentinel-5p-l2-np-bd6-offl": "sentinel-5p-l2-np-bd6-offl",
    "sentinel-5p-l2-np-bd7-offl": "sentinel-5p-l2-np-bd7-offl",
    # Level 2 normalized radiance products - NRTI
    "sentinel-5p-l2-np-bd3-nrti": "sentinel-5p-l2-np-bd3-nrti",
    "sentinel-5p-l2-np-bd6-nrti": "sentinel-5p-l2-np-bd6-nrti",
    "sentinel-5p-l2-np-bd7-nrti": "sentinel-5p-l2-np-bd7-nrti",
    # Level 2 normalized radiance products - RPRO
    "sentinel-5p-l2-np-bd3-rpro": "sentinel-5p-l2-np-bd3-rpro",
    "sentinel-5p-l2-np-bd6-rpro": "sentinel-5p-l2-np-bd6-rpro",
    "sentinel-5p-l2-np-bd7-rpro": "sentinel-5p-l2-np-bd7-rpro",
    # Level 1B radiance products - OFFL
    "sentinel-5p-l1-ra-bd1-offl": "sentinel-5p-l1-ra-bd1-offl",
    "sentinel-5p-l1-ra-bd2-offl": "sentinel-5p-l1-ra-bd2-offl",
    "sentinel-5p-l1-ra-bd3-offl": "sentinel-5p-l1-ra-bd3-offl",
    "sentinel-5p-l1-ra-bd4-offl": "sentinel-5p-l1-ra-bd4-offl",
    "sentinel-5p-l1-ra-bd5-offl": "sentinel-5p-l1-ra-bd5-offl",
    "sentinel-5p-l1-ra-bd6-offl": "sentinel-5p-l1-ra-bd6-offl",
    "sentinel-5p-l1-ra-bd7-offl": "sentinel-5p-l1-ra-bd7-offl",
    "sentinel-5p-l1-ra-bd8-offl": "sentinel-5p-l1-ra-bd8-offl",
    # Level 1B radiance products - NRTI
    "sentinel-5p-l1-ra-bd1-nrti": "sentinel-5p-l1-ra-bd1-nrti",
    "sentinel-5p-l1-ra-bd2-nrti": "sentinel-5p-l1-ra-bd2-nrti",
    "sentinel-5p-l1-ra-bd3-nrti": "sentinel-5p-l1-ra-bd3-nrti",
    "sentinel-5p-l1-ra-bd4-nrti": "sentinel-5p-l1-ra-bd4-nrti",
    "sentinel-5p-l1-ra-bd5-nrti": "sentinel-5p-l1-ra-bd5-nrti",
    "sentinel-5p-l1-ra-bd6-nrti": "sentinel-5p-l1-ra-bd6-nrti",
    "sentinel-5p-l1-ra-bd7-nrti": "sentinel-5p-l1-ra-bd7-nrti",
    "sentinel-5p-l1-ra-bd8-nrti": "sentinel-5p-l1-ra-bd8-nrti",
    # Level 1B radiance products - RPRO
    "sentinel-5p-l1-ra-bd1-rpro": "sentinel-5p-l1-ra-bd1-rpro",
    "sentinel-5p-l1-ra-bd2-rpro": "sentinel-5p-l1-ra-bd2-rpro",
    "sentinel-5p-l1-ra-bd3-rpro": "sentinel-5p-l1-ra-bd3-rpro",
    "sentinel-5p-l1-ra-bd4-rpro": "sentinel-5p-l1-ra-bd4-rpro",
    "sentinel-5p-l1-ra-bd5-rpro": "sentinel-5p-l1-ra-bd5-rpro",
    "sentinel-5p-l1-ra-bd6-rpro": "sentinel-5p-l1-ra-bd6-rpro",
    "sentinel-5p-l1-ra-bd7-rpro": "sentinel-5p-l1-ra-bd7-rpro",
    "sentinel-5p-l1-ra-bd8-rpro": "sentinel-5p-l1-ra-bd8-rpro",
    # Simplified aliases - OFFL (default)
    "s5p-no2": "sentinel-5p-l2-no2-offl",
    "s5p-o3": "sentinel-5p-l2-o3-offl",
    "s5p-so2": "sentinel-5p-l2-so2-offl",
    "s5p-ch4": "sentinel-5p-l2-ch4-offl",
    "s5p-co": "sentinel-5p-l2-co-offl",
    "s5p-hcho": "sentinel-5p-l2-hcho-offl",
    "s5p-aer-ai": "sentinel-5p-l2-aer-ai-offl",
    "s5p-aer-lh": "sentinel-5p-l2-aer-lh-offl",
    "s5p-cloud": "sentinel-5p-l2-cloud-offl",
    "s5p-o3-pr": "sentinel-5p-l2-o3-pr-offl",
    "s5p-o3-tcl": "sentinel-5p-l2-o3-tcl-offl",
    # Simplified aliases - NRTI
    "s5p-no2-nrti": "sentinel-5p-l2-no2-nrti",
    "s5p-o3-nrti": "sentinel-5p-l2-o3-nrti",
    "s5p-so2-nrti": "sentinel-5p-l2-so2-nrti",
    "s5p-ch4-nrti": "sentinel-5p-l2-ch4-nrti",
    "s5p-co-nrti": "sentinel-5p-l2-co-nrti",
    "s5p-hcho-nrti": "sentinel-5p-l2-hcho-nrti",
    "s5p-aer-ai-nrti": "sentinel-5p-l2-aer-ai-nrti",
    "s5p-aer-lh-nrti": "sentinel-5p-l2-aer-lh-nrti",
    "s5p-cloud-nrti": "sentinel-5p-l2-cloud-nrti",
    # Simplified aliases - RPRO
    "s5p-no2-rpro": "sentinel-5p-l2-no2-rpro",
    "s5p-o3-rpro": "sentinel-5p-l2-o3-rpro",
    "s5p-so2-rpro": "sentinel-5p-l2-so2-rpro",
    "s5p-ch4-rpro": "sentinel-5p-l2-ch4-rpro",
    "s5p-co-rpro": "sentinel-5p-l2-co-rpro",
    "s5p-hcho-rpro": "sentinel-5p-l2-hcho-rpro",
    "s5p-aer-ai-rpro": "sentinel-5p-l2-aer-ai-rpro",
    "s5p-aer-lh-rpro": "sentinel-5p-l2-aer-lh-rpro",
    "s5p-cloud-rpro": "sentinel-5p-l2-cloud-rpro",
    "s5p-o3-pr-rpro": "sentinel-5p-l2-o3-pr-rpro",
    "s5p-o3-tcl-rpro": "sentinel-5p-l2-o3-tcl-rpro",
}

# Product-specific mappings for Sentinel-6
SENTINEL6_MAPPINGS: ClassVar[dict[str, str]] = {
    "sentinel-6": "sentinel-6",
    "s6": "sentinel-6",
}
