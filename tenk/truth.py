"""H1 truth with the pre-registered case rulings (PREREG.md, amendment 1).

The XBRL rule leaves six firms with a positive crypto fair value but no ASU 2023-08 activity facts unscored. Each
was read in its 10-K, using the filing text only and no model answer from the full run (the check was prompted by
the Tradeweb pilot case), and ruled as below.
"""
import numpy as np

RULINGS = {
    "0001758730": (1.0, "Tradeweb: receives and holds Canton Coins as compensation for validator services"),
    "0001314196": (1.0, "OLB Group: bitcoin treasury strategy; 'Bitcoins we hold ... for our own account'"),
    "0001386044": (1.0, "Awareness Group: CLA and Candela tokens held in treasury, fair value under ASU 2023-08"),
    "0001783879": (np.nan, "Robinhood: crypto held on behalf of customers; own holdings not separable"),
    "0001218683": (np.nan, "Mawson: balance-sheet note headed 'cryptocurrencies held for customers'"),
    "0001708341": (np.nan, "All In FutureTech: no paragraph explains the tagged value"),
}


# Amendment 4 (after the full run, disclosed): corrections from a blind hand check of the six cases by the team.
RULINGS_CORRECTED = {
    "0001758730": (1.0, "Tradeweb: holder by the rule itself once 'Disposal' is matched (ProceedsFromDisposalCryptoAsset, FY2025 10-K)"),
    "0001314196": (1.0, "OLB Group: year-end CryptoAssetFairValueCurrent $87,509 (the $7 total tag is inconsistent); bitcoin treasury"),
    "0001708341": (1.0, "All In FutureTech: 'ownership of and control over' Ethereum and Bitcoin; adopted ASU 2023-08 on 1 Jan 2025"),
    "0001386044": (np.nan, "Awareness Group: tokens include its own Candela Coin (self-issued, outside ASU 2023-08)"),
    "0001218683": (np.nan, "Mawson: crypto mined on customers' machines, with a matching liability due to customers"),
    "0001783879": (np.nan, "Robinhood: crypto held on behalf of customers; own holdings not separable"),
}


def h1(u, rulings=None):
    rulings = RULINGS if rulings is None else rulings
    u = u.copy()
    u["h1_note"] = ""
    for cik, (val, note) in rulings.items():
        m = u["cik"] == cik
        u.loc[m, "h1_truth"] = val
        u.loc[m, "h1_note"] = note
    return u
