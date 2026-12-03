"""
normalize.py - vectorised (Polars) canonicalisation of business names and addresses.

Every rule here is a hand-written string rule; nothing is looked up externally.
Non-Latin scripts (Devanagari, Gujarati, Kannada, Telugu, ...) are transliterated to Latin
with `anyascii` (ISC licence, pure rule table for Unicode code points, no geo/business data).
A phonetic "skeleton" then reconciles transliterated spellings with English spellings
("imphra" -> "infr" == "infra" -> "infr", "praivet" -> "pvt").

Country is only ever used as an open-set label: nothing branches on specific countries.
"""
import re
import unicodedata

import polars as pl
from anyascii import anyascii

# ------------------------------------------------------------------ canonical token maps
NAME_CANON = {
    "corporation": "corp", "corpn": "corp", "incorporated": "inc", "limited": "ltd",
    "limitad": "ltd", "lmtd": "ltd", "ltda": "ltd", "private": "pvt", "priv": "pvt",
    "praivet": "pvt", "pte": "pvt", "prvt": "pvt", "pvte": "pvt", "company": "co",
    "compny": "co", "kampani": "co", "brothers": "bros", "bro": "bros", "international": "intl",
    "manufacturing": "mfg", "industries": "ind", "industry": "ind", "inds": "ind",
    "enterprises": "ent", "enterprise": "ent", "associates": "assoc", "association": "assn",
    "technologies": "tech", "technology": "tech", "services": "svc", "service": "svc",
    "solutions": "soln", "solution": "soln", "centre": "center", "ctr": "center",
    "et": "and", "n": "and", "elelpi": "llp", "elelsi": "llc", "e": "", "eurl": "eurl",
    "societe": "ste", "compagnie": "cie", "etablissements": "ets", "etablissement": "ets",
    "sarl": "sarl", "sas": "sas", "sasu": "sasu", "limitedd": "ltd", "pvtltd": "pvt ltd",
    "incorporation": "inc", "llc": "llc", "l": "",
}
LEGAL = {
    "corp", "inc", "ltd", "pvt", "co", "llc", "llp", "lp", "plc", "pllc", "pc", "opc", "sa",
    "sas", "sasu", "sarl", "eurl", "snc", "sci", "scp", "selarl", "ste", "cie", "ets",
    "public", "and",
}
# honorifics / injected filler observed in the training noise
FILLER = {"the", "of", "a", "an", "le", "la", "les", "de", "du", "des", "d", "mr", "mrs", "ms",
          "dr", "smt", "shri", "sri", "shree", "m", "s", "www", "com", "in", "net", "org",
          "dba", "aka", "ta", "fka"}

ADDR_CANON = {
    "road": "rd", "raod": "rd", "street": "st", "str": "st", "saint": "st", "sainte": "st",
    "avenue": "ave", "av": "ave", "avn": "ave", "boulevard": "blvd", "bd": "blvd", "bld": "blvd",
    "boul": "blvd", "drive": "dr", "lane": "ln", "court": "ct", "place": "pl", "plaza": "plz",
    "square": "sq", "highway": "hwy", "parkway": "pkwy", "terrace": "ter", "circle": "cir",
    "suite": "ste", "apartment": "apt", "apartments": "apt", "building": "bldg", "floor": "fl",
    "flr": "fl", "north": "n", "south": "s", "east": "e", "west": "w", "mount": "mt",
    "fort": "ft", "unit": "unit", "marg": "rd", "sadak": "rd", "salai": "rd", "sector": "sec",
    "sect": "sec", "phase": "ph", "district": "dist", "distt": "dist", "colony": "col",
    "cly": "col", "extension": "extn", "ext": "extn", "nagar": "ngr", "chemin": "chem",
    "route": "rte", "allee": "all", "impasse": "imp", "r": "rue", "cedex": "", "bis": "",
    "near": "", "nr": "", "opp": "", "opposite": "", "behind": "", "no": "", "number": "",
    "house": "", "h": "", "door": "", "flat": "", "plot": "", "shop": "", "block": "",
    "the": "", "of": "", "de": "", "la": "", "le": "", "du": "", "des": "", "d": "", "l": "",
    "and": "", "et": "", "null": "", "cdp": "", "city": "", "town": "", "county": "",
    "first": "1", "second": "2", "third": "3", "ground": "0",
}
NULL_ADDR = {"null", "<null>", "none", "nan", "n/a", "na", "-", "--", "unknown"}

# states / regions -> short forms (hand-written, small, allowed: general-language dictionary)
STATE_ALIASES = {
    "uttar pradesh": "up", "madhya pradesh": "mp", "andhra pradesh": "ap",
    "himachal pradesh": "hp", "arunachal pradesh": "ar", "tamil nadu": "tn", "west bengal": "wb",
    "maharashtra": "mh", "karnataka": "ka", "gujarat": "gj", "rajasthan": "rj", "kerala": "kl",
    "telangana": "tg", "haryana": "hr", "punjab": "pb", "bihar": "br", "jharkhand": "jh",
    "uttarakhand": "uk", "chhattisgarh": "cg", "odisha": "od", "orissa": "od", "assam": "as",
    "goa": "ga", "delhi": "dl", "jammu and kashmir": "jk", "puducherry": "py",
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca",
    "colorado": "co", "connecticut": "ct", "delaware": "de", "florida": "fl", "georgia": "ga",
    "hawaii": "hi", "idaho": "id", "illinois": "il", "indiana": "in", "iowa": "ia",
    "kansas": "ks", "kentucky": "ky", "louisiana": "la", "maine": "me", "maryland": "md",
    "massachusetts": "ma", "michigan": "mi", "minnesota": "mn", "mississippi": "ms",
    "missouri": "mo", "montana": "mt", "nebraska": "ne", "nevada": "nv", "new hampshire": "nh",
    "new jersey": "nj", "new mexico": "nm", "new york": "ny", "north carolina": "nc",
    "north dakota": "nd", "ohio": "oh", "oklahoma": "ok", "oregon": "or", "pennsylvania": "pa",
    "rhode island": "ri", "south carolina": "sc", "south dakota": "sd", "tennessee": "tn",
    "texas": "tx", "utah": "ut", "vermont": "vt", "virginia": "va", "washington": "wa",
    "west virginia": "wv", "wisconsin": "wi", "wyoming": "wy", "district of columbia": "dc",
    # renamed cities (old -> new): common transliteration/old-name noise in the data
    "bombay": "mumbai", "madras": "chennai", "calcutta": "kolkata", "bangalore": "bengaluru",
    "gurgaon": "gurugram", "poona": "pune", "baroda": "vadodara", "cochin": "kochi",
    "trivandrum": "thiruvananthapuram", "mysore": "mysuru", "hissar": "hisar",
    "new delhi": "delhi",
}

_CONS = "bcdfgjklmnpqrstvwxz"


def _translit(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return anyascii(s) if not s.isascii() else s


def ascii_column(df: pl.DataFrame, col: str) -> pl.DataFrame:
    """Accent strip + transliterate only the unique non-ASCII values, then join back."""
    vals = df.filter(pl.col(col).str.contains(r"[^\x00-\x7F]")).get_column(col).unique()
    mapping = pl.DataFrame({col: vals, "_tr": [_translit(v) for v in vals.to_list()]},
                           schema={col: pl.String, "_tr": pl.String})
    return (df.join(mapping, on=col, how="left", maintain_order="left")
            .with_columns(pl.coalesce("_tr", col).alias(col)).drop("_tr"))


def skeleton_expr(col: pl.Expr) -> pl.Expr:
    """Phonetic key per word: robust to typos, doubled letters and Indic transliteration."""
    e = (col.str.replace_all(r"ph", "f").str.replace_all(r"ck", "k").str.replace_all(r"[cq]", "k")
         .str.replace_all(r"x", "ks").str.replace_all(r"w", "v").str.replace_all(r"z", "s")
         .str.replace_all(r"y", "i").str.replace_all(r"ee", "i").str.replace_all(r"oo", "u")
         .str.replace_all(f"([{_CONS}])h", "$1")
         .str.replace_all(f"m([{_CONS.replace('m', '')}])", "n$1")
         .str.replace_all(r"\B[aeiou]", ""))
    for ch in "abcdefghijklmnopqrstuvwxyz":
        e = e.str.replace_all(ch + "{2,}", ch)
    return e


def _clean_base(col: pl.Expr) -> pl.Expr:
    return (col.str.to_lowercase()
            .str.replace_all(r"&", " and ").str.replace_all(r"\+", " and ")
            .str.replace_all(r"['`´’]", "")
            .str.replace_all(r"\.(com|in|net|org|co)\b", " ")
            # leetspeak inside words (pyr0tech, g0) : digit 0 between letters -> o
            .str.replace_all(r"([a-z])0", "${1}o").str.replace_all(r"0([a-z])", "o${1}"))


def _collapse_acronyms(col: pl.Expr) -> pl.Expr:
    # "e.u.r.l." / "i.b.m" -> "eurl" / "ibm"
    return col.str.replace_all(r"\b([a-z])\.([a-z])\.(?:([a-z])\.)?(?:([a-z])\.?)?", "$1$2$3$4")


def _canon(tokens: pl.Expr, cmap: dict) -> pl.Expr:
    return tokens.list.eval(pl.element().replace(cmap)).list.eval(
        pl.element().filter(pl.element() != ""))


def _state_replace(col: pl.Expr) -> pl.Expr:
    pat = r"\b(" + "|".join(sorted(map(re.escape, STATE_ALIASES), key=len, reverse=True)) + r")\b"
    keys = list(STATE_ALIASES)
    # polars replace_many handles literal multi-pattern replacement efficiently
    return col.str.replace_many([f" {k} " for k in keys], [f" {STATE_ALIASES[k]} " for k in keys])


def prepare(df: pl.DataFrame) -> pl.DataFrame:
    """df: entity_id, business_name, business_address, country  ->  normalised frame."""
    df = df.with_columns(pl.col("business_name", "business_address").fill_null(""))
    df = ascii_column(ascii_column(df, "business_name"), "business_address")
    name = _collapse_acronyms(_clean_base(pl.col("business_name")))
    # tokens (split pvtltd / (ltd) / [ltd] etc. on any non-alnum)
    df = df.with_columns(
        _name_raw=name.str.replace_all(r"[^a-z0-9]+", " ").str.strip_chars(),
        country_key=pl.col("country").str.to_lowercase().str.replace_all(r"[^a-z0-9]", ""),
    )
    df = df.with_columns(_ntok=_canon(pl.col("_name_raw").str.split(" "), NAME_CANON)
                         .list.eval(pl.element().str.split(" ")).list.eval(pl.element().flatten()))
    df = df.with_columns(_ntok=pl.col("_ntok").list.eval(pl.element().filter(pl.element() != "")))
    core = pl.col("_ntok").list.eval(
        pl.element().filter(~pl.element().is_in(list(LEGAL | FILLER))))
    df = df.with_columns(
        name_norm=pl.col("_ntok").list.join(" "),
        name_legal=pl.col("_ntok").list.eval(pl.element().filter(pl.element().is_in(list(LEGAL - {"and"}))))
        .list.unique().list.sort().list.join(" "),
        _core=core.list.unique(maintain_order=True),
    )
    df = df.with_columns(_core=pl.when(pl.col("_core").list.len() > 0).then(pl.col("_core"))
                         .otherwise(pl.col("_ntok")))
    df = df.with_columns(
        name_core=pl.col("_core").list.join(" "),
        name_sorted=pl.col("_core").list.sort().list.join(" "),
        name_compact=pl.col("_core").list.join(""),
    )
    df = df.with_columns(name_skel=skeleton_expr(pl.col("name_core")))
    df = df.with_columns(name_skel_sorted=pl.col("name_skel").str.split(" ").list.sort().list.join(" "))

    # ------------------------------------------------------------------ address
    a = _clean_base(pl.col("business_address"))
    a = pl.when(a.str.strip_chars().is_in(list(NULL_ADDR))).then(pl.lit("")).otherwise(a)
    a = a.str.replace_all(r"<null>|\bnull\b", " ")
    a = (" " + a.str.replace_all(r"[^a-z0-9/\-]+", " ") + " ")
    a = _state_replace(a)
    # ordinals 2nd/3rd/4th/18st -> number ; "no.7" handled by split
    a = a.str.replace_all(r"\b(\d+)(st|nd|rd|th|er|eme|e)\b", "$1")
    df = df.with_columns(_addr=a)
    df = df.with_columns(_atok=_canon(pl.col("_addr").str.replace_all(r"[/\-]", " ")
                                      .str.strip_chars().str.split(" "), ADDR_CANON))
    df = df.with_columns(
        addr_norm=pl.col("_atok").list.join(" "),
        # number tokens (strip leading zeros: 00160 -> 160); compound house ids like 1-9-9/3
        addr_nums=pl.col("_atok").list.eval(pl.element().filter(pl.element().str.contains(r"^0*[1-9]\d*$"))
                                            .str.strip_chars_start("0")).list.unique(maintain_order=True),
        addr_words=pl.col("_atok").list.eval(pl.element().filter(
            ~pl.element().str.contains(r"^\d+$") & (pl.element().str.len_chars() > 1))),
    )
    df = df.with_columns(
        addr_first_num=pl.col("addr_nums").list.first().fill_null(""),
        addr_postal=pl.col("addr_nums").list.eval(pl.element().filter(
            pl.element().str.len_chars().is_in([5, 6]))).list.last().fill_null(""),
        addr_skel=skeleton_expr(pl.col("addr_words").list.join(" ")),
    )
    df = df.with_columns(addr_nums_s=pl.col("addr_nums").list.join(" "),
                         addr_words_s=pl.col("addr_words").list.join(" "))
    return df.select(
        "entity_id", "country_key", "name_norm", "name_core", "name_sorted", "name_compact",
        "name_skel", "name_skel_sorted", "name_legal", "addr_norm", "addr_words_s", "addr_nums_s",
        "addr_first_num", "addr_postal", "addr_skel",
    )
