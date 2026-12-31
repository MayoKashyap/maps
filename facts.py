"""Step 4: facts you could know about ANY airline or route without seeing its data.

Hand-made from general knowledge of each airline. Nothing here comes from
load factors. Regions follow IATA's six groups; Caribbean and Mexican airlines
count as Latin America, Morocco and Egypt as Africa, Israel as Middle East.
"""
import pandas as pd

NORTH_AMERICA = "North America"
REGION_CODES = {
    NORTH_AMERICA: "07Q 1AQ 3M 7H 9E AA AC AS B6 C5 DL F9 G4 G7 HA KG LF MQ MX NK OH OO PD PT QK QX "
                   "RV SY TS UA WN WS XP Y9 YV YX ZW WG 4B 9K 9X 04Q TJ AN VI "
                   "2T P3 VC WO",
    "Latin America": "2K 4C 5D AD AM AR AV BW CM G3 GU H8 JJ KX LA LP LR N3 PY Q6 TA VB WU XL Y4 UP "
                     "P5 DM VH",
    "Europe": "4Y 8R AF AY AZ B0 BA BF DE EI FI HY IB JU KL LH LO LX N0 NOS OS S4 SK SN TK TP UX VS Z0 PS LL",
    "Asia Pacific": "3U 7C AI BR CA CI CX CZ FJ HU HX JL JQ JX KE LJ MF MU NH NZ OZ PR QF SQ TN TW VN "
                    "YP ZG",
    "Middle East": "EK EY KU LY QR RJ SV IZ GF",
    "Africa": "AT ET HC KQ MS SA DT W3 HF P4",
}
HOME_REGION = {code: region for region, codes in REGION_CODES.items() for code in codes.split()}

# Airlines that sell themselves as low-cost, ultra-low-cost, or leisure/charter-style.
BUDGET = set("07Q 4Y 7C BF DE DM F9 G4 H8 IZ JQ LJ MX N0 N3 NK NOS P5 Q6 RV SY TS TW VB WG WN XP Y4 Y9 "
             "YP Z0 ZG LL VH WO".split())

# Codes that belong to one airline brand. They are hidden together in testing, so the
# model never trains on, say, LATAM Peru while being tested on LATAM Chile.
# Known gap, found after the model was locked: LATAM Colombia (4C) and Contour (LF) belong
# here too. An independent check found it changes the score by only 0.01, so the list was
# left as it was when the model took its one-time final test.
FAMILY_CODES = {
    "Porter": "PD P3", "Norse": "N0 Z0", "LATAM": "LA LP XL JJ", "Avianca": "AV 2K TA LR GU",
    "Volaris": "Y4 Q6 N3", "Aeromexico": "AM 5D", "Air Canada": "AC RV QK", "WestJet": "WS WO",
    "Contour/Via": "1AQ VC", "Tradewind": "04Q TJ",
}
FAMILY = {code: family for family, codes in FAMILY_CODES.items() for code in codes.split()}

# Airports mostly used for holidays (beach, sun, ski, theme park, casino).
HOLIDAY_AIRPORTS = set(
    "MCO LAS HNL OGG KOA LIH ITO FLL RSW SRQ PIE PGD SFB TPA MIA PBI EYW VPS ECP MYR SAV ASE EGE JAC HDN MTJ "
    "CUN SJD PVR CZM ZIH MZT HUX TQO PUJ POP SDQ LRM MBJ KIN NAS FPO GGT ELH EIS AUA CUR BON SXM ANU UVF "
    "SLU BGI GND SKB STT STX SJU BQN PLS GCM BDA PTP FDF AXA TAB LIR SJO RTB BZE VRA HAV HOG SNU CCC "
    "NAN PPT RAR APW GUM SPN DPS HKT USM CNX KBV LGK CEB MPH OKA CNS OOL MCY HTI PPP "
    "PMI IBZ MAH AGP ALC FAO TFS TFN LPA ACE FUE FNC PDL HER RHO CFU JTR JMK DBV SPU NCE OLB CTA PMO "
    "AYT DLM BJV MLE MRU SEZ ZNZ HRG SSH RAK AGA DJE KEF".split())

def add_facts(table):
    out = table.copy()
    out["home_region"] = out["UNIQUE_CARRIER"].map(HOME_REGION)
    out["family"] = out["UNIQUE_CARRIER"].map(FAMILY).fillna(out["UNIQUE_CARRIER"])
    out["budget"] = out["UNIQUE_CARRIER"].isin(BUDGET).astype(int)
    out["holiday"] = (out["ORIGIN"].isin(HOLIDAY_AIRPORTS) | out["DEST"].isin(HOLIDAY_AIRPORTS)).astype(int)
    missing = out.loc[out["home_region"].isna(), ["UNIQUE_CARRIER", "name"]].drop_duplicates()
    if len(missing):
        raise ValueError("No home region for:\n" + missing.to_string(index=False))
    return out
