"""Post-run verification binds a result value/range to its own unit.

No model calls, retrieval changes or score-threshold fitting. These mechanical
checks supplement, and do not replace, semantic answer grading.
"""
import re
from .diagnostics import CALCULATIONS


NUMBER = r'[+-]?\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?'
UNITS = {
    'раза': r'(?:раз\w*|крат\w*)\b',
    'лет': r'(?:лет|год\w*)\b',
    'процентных пункта': r'(?:процентн\w*\s+пункт\w*|п\.?\s*п\.?)',
    '%': r'(?:%|процент(?:а|ов)?\b)',
    'т': r'(?:[тt]\b|тонн\w*)',
    'К': r'(?:[КK]\b|кельвин\w*)',
    'кг': r'(?:кг\b|kg\b|килограмм\w*)',
    'г': r'(?:[гg]\b|грамм\w*)',
    'м': r'(?:[мm]\b|метр\w*)',
    'мм': r'(?:мм\b|mm\b|миллиметр\w*)',
    'кДж': r'(?:кДж\b|kJ\b|килоджоул\w*)',
    'месяцев': r'(?:мес\.?\b|месяц\w*)'}


def result_values(answer, unit):
    # Strip presentation markup without changing operands, values or units.
    answer=re.sub(r'\\(?:text|mathrm|operatorname)\s*\{([^{}]*)\}',r'\1',answer)
    answer=re.sub(r'\\(?:approx|simeq|sim)\b',' ',answer).replace('−','-')
    answer=re.sub(r'\\[,;! ]',' ',answer).replace('\\%','%')
    for token in ('$', '**', '`', '\\(', '\\)', '\\[', '\\]'):
        answer=answer.replace(token,'')
    scientific=re.compile(fr'(?P<n>{NUMBER})\s*(?:×|\*|\\times|\\cdot)\s*10\s*\^\s*\{{?(?P<e>[+-]?\d+)\}}?')
    def scientific_value(match):
        number=float(re.sub(r'[ \u00a0\u202f]','',match['n']).replace(',','.'))
        exponent=int(match['e'])
        if abs(exponent)>308:return match.group()
        return format(number*10.**exponent,'.15g')
    answer=scientific.sub(scientific_value,answer)
    pattern = re.compile(fr'(?<![\w.,])(?P<a>{NUMBER})(?:\s*(?:–|—|-|до)\s*(?P<b>{NUMBER}))?'
                         fr'\s*(?P<scale>(?:тыс(?:яч\w*)?|млн|млрд)\.?\s*)?(?:{UNITS[unit]})', re.I)
    values = []
    for match in pattern.finditer(answer):
        raw_scale=(match['scale'] or '').strip().rstrip('.')
        scale = 1000 if raw_scale.startswith('тыс') else 1000000 if raw_scale=='млн' else 1000000000 if raw_scale=='млрд' else 1
        for field in ('a','b'):
            if match[field]:
                number = re.sub(r'[ \u00a0\u202f]', '', match[field]).replace(',','.')
                values.append(float(number)*scale)
    return values


def calculation_audit(case, answer):
    if 'calculation_gold' in case:
        gold = case['calculation_gold']; expected = gold['expected_values']
        unit = gold['expected_unit']; tolerance = gold['tolerance']
    elif case['id'] in CALCULATIONS:
        gold = CALCULATIONS[case['id']]; expected = [gold['result']]
        unit = 'раза' if gold['unit']=='times' else 'процентных пункта';tolerance=gold['tolerance']
    else:
        return None
    found=result_values(answer,unit)
    return {'verified':all(any(abs(v-e)<=tolerance for v in found) for e in expected),
            'expected_values':expected,'expected_unit':unit,'matched_value_unit_pairs':found,
            'tolerance':tolerance}
