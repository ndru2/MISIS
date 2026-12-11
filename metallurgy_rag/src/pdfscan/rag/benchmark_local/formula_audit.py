"""Conservative formula surface checks, including molecular gases and ions."""
import re
import unicodedata
from pdfscan.rag.normalize import normalize_query

ELEMENTS=set('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og'.split())
PATTERN=re.compile(r'(?<![A-Za-z])(?:[A-Z][a-z]?\d*)+(?:[+-])?(?![a-z])')


def formula_tokens(text):
    text=unicodedata.normalize('NFKC',normalize_query(text)).replace('−','-')
    result=set()
    for match in PATTERN.finditer(text):
        token=match.group();symbols=re.findall(r'[A-Z][a-z]?',token)
        if all(s in ELEMENTS for s in symbols) and (len(symbols)>1 or re.search(r'\d|[+-]',token)):
            result.add(token)
    return result
