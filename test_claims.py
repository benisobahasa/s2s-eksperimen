from claims import claims
n = lambda *v: [("NUM", float(x)) for x in v]
assert claims("dua puluh lima ribu") == n(25000) == claims("25.000")
assert claims("seratus dua belas") == n(112)
assert claims("telung atus") == n(300)
assert claims("5 juta") == n(5_000_000)
assert claims("aku ora teka") == [("NEG", "ora")]
assert claims("halo apa kabar") == []
print("OK")
