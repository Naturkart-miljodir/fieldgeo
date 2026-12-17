NIN2_TO_NIN3 = {
    "F": "NA-F",  # vann
    "I1": "NA-I",  # is
    "T1": "NA-TA01",  # nakent berg
    "T3": "NA-TA03",  # fjellhei, leiside og tundra -> arktisk-alpin hei of leside
    "T22": "NA-TA04",  # fjellgrashei og grastundra -> arktisk-alpin grasmark
    "T7": "NA-TC08",  # snoleie
    "T13": "NA-TD01",  # rasmark
    "T14": "NA-TD06",  # rabbe
    "T17": "NA-TE02",  # aktiv skredmark
    "T19": "NA-TE05",  # oppfrysningsmark
    "T27": "NA-TG01",  # blokkmark -> nakne losmasser
    "V1": "NA-VA01",  # apen jordvannsmyr
    "V4": "NA-VC03",  # kaldkilde -> grunnkilde
    "V6": "NA-VC04",  # vatsnoleie og snoleiekilde -> vat- og kilde snoleie
}

NIN3_TO_NIN2 = {v: k for k, v in NIN2_TO_NIN3.items()}

# Add new AR50 mapping
AR50_TO_NIN3 = {
    "70": "NA-I",  # is/isbre
    "81": "NA-F",  # vann
}
